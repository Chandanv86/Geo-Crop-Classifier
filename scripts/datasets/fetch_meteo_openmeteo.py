"""
Daily weather (ERA5 / ERA5-Land reanalysis) per 0.1-degree cell from the Open-Meteo Historical Weather API,
for GDD and the Presto ERA5 channels. AgERA5 is not available on the CDSE openEO back-end.

API: https://archive-api.open-meteo.com/v1/archive  (free, no key; only cell-centre coordinates are sent)
Licence: Open-Meteo data CC-BY-4.0 (ERA5: Copernicus Climate Change Service).

Input : labels_harmonized.parquet (needs geometry, window_start, window_end)
Output: <out_dir>/<cell>_<start>_<end>.json (raw daily response, cached) and meteo_daily.parquet
        columns: cell, date, tmax, tmin, tmean, precip_mm
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import geopandas as gpd
import httpx
import numpy as np
import pandas as pd

API = "https://archive-api.open-meteo.com/v1/archive"
DAILY = "temperature_2m_max,temperature_2m_min,temperature_2m_mean,precipitation_sum"


def cell_of(x, y, deg=0.1):
    return f"{int(np.floor(x / deg))}_{int(np.floor(y / deg))}"


def main(labels: str, out_dir: str) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    g = gpd.read_parquet(labels)
    c = g.geometry.representative_point()
    g["cell"] = [cell_of(x, y) for x, y in zip(c.x, c.y)]
    jobs = g.groupby(["cell", "window_start", "window_end"]).size().reset_index()[["cell", "window_start", "window_end"]]
    print(f"{len(jobs)} (cell, window) requests")
    frames = []
    with httpx.Client(timeout=60) as cl:
        for i, (cell, ws, we) in enumerate(jobs.itertuples(index=False)):
            f = out / f"{cell}_{ws}_{we}.json"
            if not f.exists():
                cx, cy = (int(v) for v in cell.split("_"))
                lat, lon = (cy + 0.5) * 0.1, (cx + 0.5) * 0.1
                end = (pd.Timestamp(we) - pd.Timedelta(days=1)).date().isoformat()
                for attempt in range(5):
                    r = cl.get(API, params={"latitude": round(lat, 3), "longitude": round(lon, 3), "start_date": ws,
                                            "end_date": end, "daily": DAILY, "timezone": "UTC"})
                    if r.status_code == 200:
                        f.write_text(r.text)
                        break
                    time.sleep(5 * (attempt + 1))
                else:
                    print("failed", cell, ws, r.status_code, r.text[:200])
                    continue
                time.sleep(0.15)
            d = json.loads(f.read_text())["daily"]
            df = pd.DataFrame({"date": pd.to_datetime(d["time"]), "tmax": d["temperature_2m_max"],
                               "tmin": d["temperature_2m_min"], "tmean": d["temperature_2m_mean"],
                               "precip_mm": d["precipitation_sum"]})
            df["cell"], df["window_start"] = cell, ws
            frames.append(df)
            if i % 100 == 0:
                print(i, "/", len(jobs))
    allm = pd.concat(frames, ignore_index=True)
    allm.to_parquet(out / "meteo_daily.parquet")
    print("rows", len(allm), "->", out / "meteo_daily.parquet")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
