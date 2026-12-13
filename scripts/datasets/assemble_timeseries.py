"""
Join the per-cluster openEO CSVs back to their samples and labels.

Each <ts_dir>/<cluster>.csv has rows (date, feature_index, B02..B12, VV, VH, DEM); feature_index is the
position of the sample in the FeatureCollection that was sent, recorded in <ts_dir>/_jobs.json.

Output: <ts_dir>/timeseries_long.parquet with
  sample_id, label, season, source, date, B02..B12 (reflectance x1e4), VV, VH (linear), DEM
Rows with every S2 band missing keep NaN (cloud); the model code handles gaps.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd


def main(ts_dir: str, labels: str) -> int:
    d = Path(ts_dir)
    status = json.loads((d / "_jobs.json").read_text())
    frames = []
    for key, st in status.items():
        f = d / f"{key}.csv"
        if st.get("state") != "finished" or not f.exists() or "sample_ids" not in st:
            continue
        df = pd.read_csv(f)
        if df.empty:
            continue
        df["sample_id"] = df["feature_index"].map(dict(enumerate(st["sample_ids"])))
        df["cluster"] = key
        frames.append(df.drop(columns=["feature_index"]))
    if not frames:
        print("no finished clusters yet")
        return 1
    ts = pd.concat(frames, ignore_index=True)
    ts["date"] = pd.to_datetime(ts["date"]).dt.tz_localize(None)
    lab = gpd.read_parquet(labels)[["sample_id", "label", "season", "source", "year"]]
    ts = ts.merge(lab, on="sample_id", how="left")
    out = d / "timeseries_long.parquet"
    ts.to_parquet(out)
    n = ts.sample_id.nunique()
    print(f"{len(ts)} rows, {n} samples, {ts.cluster.nunique()} clusters -> {out}")
    print("S2 missing share:", round(ts["B04"].isna().mean(), 3), "| S1 missing share:", round(ts["VV"].isna().mean(), 3))
    print(ts.drop_duplicates("sample_id").groupby(["season", "label"]).size().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
