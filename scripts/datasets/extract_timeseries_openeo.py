"""
Extract per-field (or per-point) satellite time series with openEO on CDSE, for model training.

For every sample polygon the back-end computes the MEAN over the polygon of:
  * Sentinel-2 L2A: B02 B03 B04 B05 B06 B07 B08 B8A B11 B12 (SCL cloud/shadow/snow masked), median per period
  * Sentinel-1 GRD: VV, VH (sigma0, linear power), mean per period
  * AgERA5 (if available on the back-end): temperature min/max/mean, precipitation, daily -> period
  * Copernicus DEM 30 m: elevation (static)
Period = "dekad" (10 days) by default, so short events (rice flooding, harvest) are not averaged away.

Samples are grouped into small spatial clusters (one openEO batch job each, a few km wide) so each job
reads little imagery. Results are cached per cluster; re-running skips finished clusters.

Input: a GeoParquet with columns sample_id, geometry (Polygon or Point; points are buffered).
Output: <out_dir>/<cluster>.csv per cluster (openEO vector-cube CSV), plus _jobs.json (status log).

Usage:
  python scripts/datasets/extract_timeseries_openeo.py SAMPLES.parquet OUT_DIR --start 2021-06-01 --end 2022-06-01
       [--period dekad|month] [--cell-deg 0.1] [--max-clusters N] [--no-meteo]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import geopandas as gpd
import shapely
import pandas as pd
import numpy as np
import openeo
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

S2_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
SCL_INVALID = [0, 1, 3, 8, 9, 10, 11]
log = logging.getLogger("extract")


def connect():
    con = openeo.connect(os.getenv("OPENEO_BACKEND_URL", "https://openeo.dataspace.copernicus.eu"))
    cid, sec = os.getenv("CDSE_CLIENT_ID"), os.getenv("CDSE_CLIENT_SECRET")
    if not (cid and sec):
        raise SystemExit("CDSE_CLIENT_ID / CDSE_CLIENT_SECRET missing in .env")
    con.authenticate_oidc_client_credentials(client_id=cid, client_secret=sec)
    return con


def build_cube(con, extent, start, end, period, meteo: bool):
    s2 = con.load_collection("SENTINEL2_L2A", spatial_extent=extent, temporal_extent=[start, end],
                             bands=S2_BANDS + ["SCL"], max_cloud_cover=95)
    scl = s2.band("SCL")
    invalid = None
    for c in SCL_INVALID:
        invalid = (scl == c) if invalid is None else (invalid | (scl == c))
    s2 = s2.filter_bands(S2_BANDS).mask(invalid).aggregate_temporal_period(period=period, reducer="median")

    s1 = (con.load_collection("SENTINEL1_GRD", spatial_extent=extent, temporal_extent=[start, end], bands=["VV", "VH"])
          .sar_backscatter(coefficient="sigma0-ellipsoid")
          .aggregate_temporal_period(period=period, reducer="mean")
          .resample_cube_spatial(s2))
    cube = s2.merge_cubes(s1)

    dem = (con.load_collection("COPERNICUS_30", spatial_extent=extent, bands=["DEM"])
           .reduce_dimension(dimension="t", reducer="max")
           .resample_cube_spatial(s2))
    cube = cube.merge_cubes(dem)

    if meteo:
        met = (con.load_collection("AGERA5", spatial_extent=extent, temporal_extent=[start, end],
                                   bands=["temperature-min", "temperature-max", "temperature-mean", "precipitation-flux"])
               .aggregate_temporal_period(period=period, reducer="mean")
               .resample_cube_spatial(s2, method="bilinear"))
        cube = cube.merge_cubes(met)
    return cube


def clusters(gdf: gpd.GeoDataFrame, cell_deg: float, max_per_job: int = 0):
    """Key = grid cell + season window. Cells with more than max_per_job samples are split into
    spatially compact chunks (sorted along a 0.02-degree row/column snake) suffixed _cNN, because
    one openEO request cannot carry an unlimited number of inline polygons (HTTP 413)."""
    c = gdf.geometry.representative_point()
    key = (np.floor(c.x / cell_deg).astype(int).astype(str) + "_" + np.floor(c.y / cell_deg).astype(int).astype(str)
           + "_" + gdf.window_start.astype(str).str[:7] + "_" + gdf.window_end.astype(str).str[:7])
    gdf = gdf.assign(_cluster=key.values, _x=c.x.values, _y=c.y.values)
    if max_per_job:
        parts = []
        for k, g in gdf.groupby("_cluster", sort=False):
            if len(g) <= max_per_job:
                parts.append(g)
                continue
            row = np.floor(g._y / 0.02).astype(int)
            snake = np.where(row % 2 == 0, g._x, -g._x)
            g = g.assign(_r=row.values, _s=snake).sort_values(["_r", "_s"])
            n = int(np.ceil(len(g) / max_per_job))
            idx = np.array_split(np.arange(len(g)), n)
            for i, ix in enumerate(idx):
                parts.append(g.iloc[ix].assign(_cluster=f"{k}_c{i:02d}"))
        gdf = pd.concat(parts)
    return gdf.drop(columns=[c for c in ("_x", "_y", "_r", "_s") if c in gdf])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("samples")
    ap.add_argument("out_dir")
    ap.add_argument("--start", default="", help="used when the samples have no window_start column")
    ap.add_argument("--end", default="", help="exclusive")
    ap.add_argument("--period", default="dekad")
    ap.add_argument("--cell-deg", type=float, default=0.1)
    ap.add_argument("--point-buffer-m", type=float, default=15.0)
    ap.add_argument("--inset-m", type=float, default=1.0, help="shrink polygons so adjacent fields do not touch")
    ap.add_argument("--max-clusters", type=int, default=0)
    ap.add_argument("--max-per-job", type=int, default=400, help="split bigger clusters (request-size limit)")
    ap.add_argument("--min-samples", type=int, default=1, help="skip clusters with fewer samples")
    ap.add_argument("--only", default="", help="comma-separated sample_ids, or @file.csv with a sample_id column")
    ap.add_argument("--no-meteo", action="store_true")
    ap.add_argument("--parallel", type=int, default=2, help="concurrent batch jobs")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gdf = gpd.read_parquet(args.samples).to_crs(4326)
    if "window_start" not in gdf:
        if not (args.start and args.end):
            raise SystemExit("--start/--end required when samples have no window columns")
        gdf["window_start"], gdf["window_end"] = args.start, args.end
    gdf = gdf[["sample_id", "window_start", "window_end", "geometry"]]
    if args.only:
        ids = (pd.read_csv(args.only[1:]).sample_id.astype(str).tolist() if args.only.startswith("@")
               else args.only.split(","))
        gdf = gdf[gdf.sample_id.astype(str).isin(ids)]
    # buffer points (in metres) so every sample is a polygon covering >= 1 pixel
    pts = gdf.geometry.geom_type == "Point"
    if pts.any():
        utm = gdf.estimate_utm_crs()
        gdf.loc[pts, "geometry"] = gdf.loc[pts].to_crs(utm).buffer(args.point_buffer_m, cap_style=3).to_crs(4326).values
    # fewer vertices -> smaller request; 0.00002 deg ~ 2 m, well under a 10 m pixel.
    # Clusters are keyed on this geometry (keep it stable so resumed runs map to the same sample sets).
    gdf["geometry"] = gdf.geometry.simplify(0.00002)
    gdf = clusters(gdf, args.cell_deg, args.max_per_job)
    # Adjacent fields (AgriFieldNet) share edges; the backend unions/reprojects them and JTS can fail with
    # "TopologyException: side location conflict". Shrink every polygon by --inset-m so neighbours no longer
    # touch (keeps the original if it would vanish), then snap to a 1e-6 degree grid.
    if args.inset_m > 0:
        utm = gdf.estimate_utm_crs()
        g_utm = gdf.geometry.to_crs(utm)
        shrunk = g_utm.buffer(-args.inset_m)
        g_utm = shrunk.where(~shrunk.is_empty & (shrunk.area > 0), g_utm)
        gdf["geometry"] = g_utm.to_crs(4326).values
    gdf["geometry"] = shapely.make_valid(shapely.set_precision(gdf.geometry.values, 1e-6))
    groups = sorted(gdf.groupby("_cluster"), key=lambda kv: -len(kv[1]))
    groups = [(k, g) for k, g in groups if len(g) >= args.min_samples]
    if args.max_clusters:
        groups = groups[: args.max_clusters]
    log.info("%d samples in %d clusters", len(gdf), len(groups))

    status_path = out / "_jobs.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    con = connect()
    running = {}

    def save_status():
        # atomic: a crash mid-write must not corrupt the resume log
        tmp = status_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(status, indent=1))
        os.replace(tmp, status_path)

    def submit(key, g):
        b = g.total_bounds
        pad = 0.002
        extent = {"west": b[0] - pad, "south": b[1] - pad, "east": b[2] + pad, "north": b[3] + pad}
        start, end = g.window_start.iloc[0], g.window_end.iloc[0]
        cube = build_cube(con, extent, start, end, args.period, not args.no_meteo)
        fc = json.loads(g[["sample_id", "geometry"]].to_json())
        vec = cube.aggregate_spatial(geometries=fc, reducer="mean")
        job = vec.create_job(title=f"ts-{out.name}-{key}", out_format="CSV")
        job.start()
        status[key] = {"job_id": job.job_id, "n": len(g), "state": "running", "submitted": time.time(),
                       "sample_ids": g.sample_id.astype(str).tolist()}
        save_status()
        return job

    # re-attach to jobs a previous run left running on the backend instead of paying for them twice
    for k, st in status.items():
        if st.get("state") == "running" and st.get("job_id") and not (out / f"{k}.csv").exists():
            running[k] = con.job(st["job_id"])
            log.info("re-attached %s job=%s", k, st["job_id"])
    todo = [(k, g) for k, g in groups if not (out / f"{k}.csv").exists() and k not in running
            and status.get(k, {}).get("state") != "error_final"]
    log.info("%d clusters to do", len(todo))
    while todo or running:
        while todo and len(running) < args.parallel:
            k, g = todo.pop(0)
            try:
                running[k] = submit(k, g)
                log.info("submitted %s (%d samples) job=%s", k, len(g), running[k].job_id)
            except Exception as e:  # noqa: BLE001
                log.warning("submit failed %s: %s", k, e)
                status[k] = {"state": "error", "error": str(e)[:500]}
        time.sleep(20)
        for k, job in list(running.items()):
            try:
                st = job.status()
            except Exception as e:  # noqa: BLE001
                log.warning("status failed %s: %s", k, e)
                continue
            if st == "finished":
                assets = job.get_results().get_assets()
                csvs = [a for a in assets if a.name.endswith(".csv")] or assets
                tmp = out / f"{k}.csv.part"
                csvs[0].download(tmp)
                os.replace(tmp, out / f"{k}.csv")
                status[k]["state"] = "finished"
                log.info("finished %s", k)
                running.pop(k)
            elif st in ("error", "canceled"):
                try:
                    logs = [l.get("message", "") for l in job.logs(level="error")][-3:]
                except Exception:  # noqa: BLE001
                    logs = []
                status[k]["state"] = "error"
                status[k]["error"] = " | ".join(logs)[:800]
                log.warning("job %s %s: %s", k, st, status[k]["error"])
                running.pop(k)
            save_status()
    done = sum(1 for v in status.values() if v.get("state") == "finished")
    log.info("done: %d finished, %d error", done, sum(1 for v in status.values() if v.get("state") == "error"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
