"""
Presto embeddings for every training sample (the WorldCereal recipe, compared against our features).

Usage:
  python scripts/training/presto_embed.py [--work DIR]

Why: WorldCereal's recipe is "Presto embeddings -> CatBoost". Is it better or worse than our engineered
features when both are trained on the same real data and the same folds?
  -> presto_emb.parquet, used by train_catboost.py --feature-set presto|hybrid

Input: cube.npz from features.py (27 dekads of the season window). Presto works on MONTHS, so each month is
the median of its 3 dekads, using only really observed values (cloud-interpolated ones are masked; Presto
was pre-trained with masking and handles gaps itself).
  - window = 9 months: rabi Sep..May (start_month 8), kharif Apr..Dec (start_month 3)
  - inputs: S2 10 bands (reflectance 0-1) + S1 VV/VH (dB) + lat/lon
  - weather and elevation are MASKED on purpose: elevation is a region leak (EDA §8.1) and the two weather
    sources disagree on rain (§7). That keeps the comparison to the same satellite information.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "services" / "worldcereal_service"))
from common import DEFAULT_WORK, S2_BANDS  # noqa: E402

START_MONTH = {"rabi": 8, "kharif": 3}       # 0-based calendar month of window month 0
N_MONTHS = 9


def monthly(z) -> tuple[np.ndarray, list[str]]:
    """(N, 27, C) dekads -> (N, 9, 12) months [S2 x10, VV_dB, VH_dB], NaN where nothing was observed."""
    ch = list(z["channels"])
    take = [ch.index(b) for b in S2_BANDS] + [ch.index("VV_dB"), ch.index("VH_dB")]
    x = z["x"][:, :, take].astype(np.float32)
    x[~z["obs"][:, :, take]] = np.nan
    n = x.shape[0]
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmedian(x.reshape(n, N_MONTHS, 3, 12), axis=2)
    # Presto keeps or drops a month's optical bands together
    s2_bad = np.isnan(m[:, :, :10]).any(2)
    m[:, :, :10][s2_bad] = np.nan
    return m, ch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(DEFAULT_WORK))
    a = ap.parse_args()
    work = Path(a.work)

    import presto_inference as pi
    if pi.resolve_backend("presto") != "presto":
        raise SystemExit("Presto encoder not available")

    z = np.load(work / "cube.npz")
    meta = pd.read_parquet(work / "features.parquet", columns=["sample_id", "label", "season", "lon", "lat"])
    meta = meta.set_index("sample_id").loc[z["sample_id"]].reset_index()
    m, _ = monthly(z)
    print(f"{len(meta)} samples, monthly tensor {m.shape}, "
          f"optical months observed: median {np.median((~np.isnan(m[:, :, 0])).sum(1)):.0f}/9")

    latlon = np.c_[meta.lat.to_numpy(), meta.lon.to_numpy()].astype(np.float32)
    emb = np.zeros((len(meta), 128), np.float32)
    for s, sm in START_MONTH.items():
        i = np.flatnonzero(meta.season.to_numpy() == s)
        emb[i] = pi.extract_embeddings(m[i], latlons=latlon[i], start_month=sm, backend="presto")
        print(f"{s}: {len(i)} embeddings")
    out = pd.DataFrame(emb, columns=[f"presto_{k:03d}" for k in range(128)])
    out.insert(0, "sample_id", meta.sample_id.to_numpy())
    out.to_parquet(work / "presto_emb.parquet")
    print("->", work / "presto_emb.parquet")

    return 0


if __name__ == "__main__":
    sys.exit(main())
