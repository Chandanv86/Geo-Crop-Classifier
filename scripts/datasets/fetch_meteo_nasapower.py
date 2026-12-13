"""
Fill the weather gaps left by fetch_meteo_openmeteo.py with NASA POWER, then write meteo_daily.parquet.

Why: the Open-Meteo free API has a per-IP daily quota. NASA POWER (MERRA-2 based, 0.5 x 0.625 degree grid)
is free, needs no account, and gives daily Tmax / Tmin / Tmean / precipitation, enough for GDD and rain
features. It is coarser than ERA5-Land (0.1 deg), so each row records which source it came from.

API: https://power.larc.nasa.gov/api/temporal/daily/point  (only grid-cell centre coordinates are sent)

Usage:
  python scripts/datasets/fetch_meteo_nasapower.py LABELS.parquet OPENMETEO_DIR POWER_DIR [--workers 4]

Output: OPENMETEO_DIR/meteo_daily.parquet with columns
  cell, window_start, date, tmax, tmin, tmean, precip_mm, meteo_source ('open-meteo' | 'nasa-power')
(cell = 0.1-degree key used by features.py; POWER values are copied to every 0.1-degree cell inside the
POWER grid cell.)
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import httpx
import numpy as np
import pandas as pd

API = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMS = "T2M_MAX,T2M_MIN,T2M,PRECTOTCORR"
LAT_STEP, LON_STEP = 0.5, 0.625            # MERRA-2 grid used by POWER meteorology


def cell_of(x, y, deg=0.1):                # same rule as fetch_meteo_openmeteo.py / features.py
    return f"{int(np.floor(x / deg))}_{int(np.floor(y / deg))}"


def power_centre(lon, lat):
    return (round(round(lon / LON_STEP) * LON_STEP, 4), round(round(lat / LAT_STEP) * LAT_STEP, 4))


def read_openmeteo(path: Path):
    p = path.stem.split("_")
    d = json.loads(path.read_text())["daily"]
    df = pd.DataFrame({"date": pd.to_datetime(d["time"]), "tmax": d["temperature_2m_max"],
                       "tmin": d["temperature_2m_min"], "tmean": d["temperature_2m_mean"],
                       "precip_mm": d["precipitation_sum"]})
    df["cell"], df["window_start"], df["meteo_source"] = f"{p[0]}_{p[1]}", p[2], "open-meteo"
    return df


def read_power(path: Path):
    d = json.loads(path.read_text())
    p = d["properties"]["parameter"]
    fill = d.get("header", {}).get("fill_value", -999.0)
    df = pd.DataFrame({"date": pd.to_datetime(list(p["T2M_MAX"].keys()), format="%Y%m%d"),
                       "tmax": list(p["T2M_MAX"].values()), "tmin": list(p["T2M_MIN"].values()),
                       "tmean": list(p["T2M"].values()), "precip_mm": list(p["PRECTOTCORR"].values())})
    return df.replace(fill, np.nan)


def main(labels: str, om_dir: str, power_dir: str, workers: int = 4) -> int:
    om, pw = Path(om_dir), Path(power_dir)
    pw.mkdir(parents=True, exist_ok=True)
    g = gpd.read_parquet(labels)
    c = g.geometry.representative_point()
    g["cell"] = [cell_of(x, y) for x, y in zip(c.x, c.y)]
    jobs = g.groupby(["cell", "window_start", "window_end"]).size().reset_index()[["cell", "window_start", "window_end"]]
    have = {f.stem for f in om.glob("*.json")}
    jobs["om_file"] = jobs.cell + "_" + jobs.window_start + "_" + jobs.window_end
    miss = jobs[~jobs.om_file.isin(have)].copy()
    cx = miss.cell.str.split("_").str[0].astype(int)
    cy = miss.cell.str.split("_").str[1].astype(int)
    centres = [power_centre((x + 0.5) * 0.1, (y + 0.5) * 0.1) for x, y in zip(cx, cy)]
    miss["plon"], miss["plat"] = [p[0] for p in centres], [p[1] for p in centres]
    miss["pfile"] = [f"{lo}_{la}_{ws}_{we}.json" for lo, la, ws, we in
                     zip(miss.plon, miss.plat, miss.window_start, miss.window_end)]
    req = miss.drop_duplicates("pfile")
    print(f"{len(jobs)} cell-windows, {len(have)} from Open-Meteo, {len(miss)} missing "
          f"-> {len(req)} NASA POWER requests")

    def fetch(r):
        f = pw / r.pfile
        if f.exists():
            return True
        end = (pd.Timestamp(r.window_end) - pd.Timedelta(days=1)).strftime("%Y%m%d")
        params = {"parameters": PARAMS, "community": "AG", "longitude": r.plon, "latitude": r.plat,
                  "start": pd.Timestamp(r.window_start).strftime("%Y%m%d"), "end": end, "format": "JSON"}
        for attempt in range(5):
            try:
                resp = httpx.get(API, params=params, timeout=120)
                if resp.status_code == 200:
                    f.write_text(resp.text)
                    return True
                if resp.status_code not in (429, 500, 502, 503, 504):
                    print("failed", r.pfile, resp.status_code, resp.text[:200])
                    return False
            except httpx.HTTPError as e:
                print("retry", r.pfile, type(e).__name__)
            time.sleep(5 * (attempt + 1))
        return False

    t0 = time.time()
    ok = 0
    with ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(fetch, req.itertuples(index=False))):
            ok += bool(res)
            if i % 50 == 0:
                print(f"{i}/{len(req)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"POWER: {ok}/{len(req)} ok")

    frames = [read_openmeteo(f) for f in om.glob("*.json")]
    cache = {}
    for r in miss.itertuples(index=False):
        f = pw / r.pfile
        if not f.exists():
            continue
        if r.pfile not in cache:
            cache[r.pfile] = read_power(f)
        df = cache[r.pfile].copy()
        df["cell"], df["window_start"], df["meteo_source"] = r.cell, r.window_start, "nasa-power"
        frames.append(df)
    allm = pd.concat(frames, ignore_index=True)
    out = om / "meteo_daily.parquet"
    allm.to_parquet(out)
    cov = allm.drop_duplicates(["cell", "window_start"]).meteo_source.value_counts().to_dict()
    print(f"rows {len(allm)}, cell-windows by source {cov} of {len(jobs)} -> {out}")
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    w = int(a[a.index("--workers") + 1]) if "--workers" in a else 4
    a = [x for x in a if x not in ("--workers", str(w))]
    sys.exit(main(a[0], a[1], a[2], w))
