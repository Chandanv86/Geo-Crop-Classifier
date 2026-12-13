"""
Label cleaning for plan v2: write the list of samples to leave out, with the reason, to
<work>/label_cleaning.csv. common.apply_class_plan() reads that file, so every trainer drops the same rows.

Rule (from the Colab run-1 error analysis, journal §13.5):
  small_field   AgriFieldNet polygons smaller than --min-area-ha (default 0.1 ha = 1,000 m2, about ten
                10 m Sentinel-2 pixels). The field average then mixes in neighbouring fields and bunds.
                Run 1 TempCNN accuracy on AgriFieldNet rose from 0.56 (smallest fifth, < 0.12 ha) to
                0.73 (largest fifth). 468 of the 722 dropped fields are "fallow", the biggest error source.

Not done, on purpose: no rule that uses model predictions to drop "wrong-looking" samples. That would
remove hard but correct samples and inflate the score. (The Pakistan rice errors turned out to be a
spatial-transfer problem, not label noise: §13.5.)

Area: polygon area in degrees^2 x (111.32 km)^2 x cos(latitude). Good to ~1 % at these field sizes.

Run:  python scripts/training/clean_labels.py [--work DIR] [--labels FILE] [--min-area-ha 0.1]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULT_LABELS, DEFAULT_WORK, LABEL_CLEANING_FILE  # noqa: E402


def field_area_ha(wkb: pd.Series) -> np.ndarray:
    g = shapely.from_wkb(wkb.values)
    lat = shapely.get_y(shapely.centroid(g))
    return shapely.area(g) * 111_320.0 ** 2 * np.cos(np.radians(lat)) / 1e4


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(DEFAULT_WORK))
    ap.add_argument("--labels", default=str(DEFAULT_LABELS))
    ap.add_argument("--min-area-ha", type=float, default=0.1)
    a = ap.parse_args()
    work = Path(a.work)

    lab = pd.read_parquet(a.labels, columns=["sample_id", "source", "label", "season", "geometry"])
    have = pd.read_parquet(work / "features.parquet", columns=["sample_id"]).sample_id
    lab = lab[lab.sample_id.isin(have)].copy()           # only samples that made it into the feature table
    lab["area_ha"] = field_area_ha(lab.geometry)

    small = lab[(lab.source == "agrifieldnet") & (lab.area_ha < a.min_area_ha)]
    out = small[["sample_id", "source", "season", "label"]].assign(
        reason="small_field", area_ha=small.area_ha.round(4))
    out.to_csv(work / LABEL_CLEANING_FILE, index=False)

    afn = (lab.source == "agrifieldnet").sum()
    print(f"AgriFieldNet fields in the feature table: {afn}; < {a.min_area_ha} ha: {len(out)} "
          f"({len(out) / max(afn, 1):.0%})")
    print(out.groupby(["season", "label"]).size().rename("dropped").to_string())
    print("->", work / LABEL_CLEANING_FILE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
