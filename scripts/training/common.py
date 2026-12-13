"""
Shared preprocessing for the crop-type training pipeline.

Input is the long table written by scripts/datasets/assemble_timeseries.py:
    one row per (sample_id, dekad) with B02..B12 (reflectance x1e4), VV, VH (linear sigma0), DEM,
    plus label, season, source, year.

Steps (in this order, every script uses them):
    1. load_long()     read one or more timeseries_long.parquet files, drop duplicate (sample, date)
    2. clean_long()    scale reflectance to 0..1, reject impossible values, S1 -> dB, add t (dekad index)
    3. add_indices()   NDVI, NDRE, NDWI, LSWI, EVI, NBR, VH/VV ratio, RVI
    4. fill_gaps()     per sample, interpolate cloudy dekads along time (keeps a mask of real observations)

The time axis is relative to the season window, so t=0 is the first dekad of the window:
    rabi   Sep 1 (Y-1) .. Jun 1 (Y)   -> 27 dekads
    kharif Apr 1 (Y)   .. Jan 1 (Y+1) -> 27 dekads
Because t means a different calendar month in each season, models are trained per season.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

S2_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
S1_BANDS = ["VV", "VH"]
INDICES = ["NDVI", "NDRE", "NDWI", "LSWI", "EVI", "NBR"]
S1_DERIVED = ["VV_dB", "VH_dB", "VHVV_dB", "RVI"]
# the per-dekad channels used by the models (S2 reflectance + optical indices + radar)
TS_CHANNELS = S2_BANDS + INDICES + S1_DERIVED
N_DEKADS = 27

import os
# data folder: D:/... on the laptop; on Colab set WC_DATA (e.g. /content/wc/external_data)
EXTERNAL = Path(os.environ.get("WC_DATA", "D:/Projects/worldcereal-india-platform/external_data"))
DEFAULT_LONG = [EXTERNAL / "ts" / "full" / "timeseries_long.parquet"]
DEFAULT_LABELS = EXTERNAL / "labels_harmonized.parquet"
DEFAULT_METEO = EXTERNAL / "meteo" / "meteo_daily.parquet"
DEFAULT_WORK = EXTERNAL / "training"


def dekad_number(ts: pd.Series) -> pd.Series:
    """Absolute dekad count (3 per month)."""
    ts = pd.to_datetime(ts)
    return ts.dt.year * 36 + (ts.dt.month - 1) * 3 + np.minimum((ts.dt.day - 1) // 10, 2)


def window_start_for(season: pd.Series, year: pd.Series) -> pd.Series:
    """Season window start; must match scripts/datasets/harmonize_labels.py."""
    y = year.astype(int)
    rabi = pd.to_datetime((y - 1).astype(str) + "-09-01")
    kharif = pd.to_datetime(y.astype(str) + "-04-01")
    return rabi.where(season == "rabi", kharif)


def load_long(paths) -> pd.DataFrame:
    frames = [pd.read_parquet(p) for p in paths if Path(p).exists()]
    if not frames:
        raise SystemExit(f"no time-series files found in {list(map(str, paths))}")
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["label"]).drop_duplicates(["sample_id", "date"])
    return df


def clean_long(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    refl = df[S2_BANDS].astype(float) / 1e4
    # SCL masking already removed clouds; this catches leftovers: haze/saturation (>1), no-data (<=0),
    # and very bright blue (cloud edges / snow)
    bad = (refl <= 0).any(axis=1) | (refl > 1).any(axis=1) | (refl["B02"] > 0.25)
    refl[bad] = np.nan
    df[S2_BANDS] = refl
    for b in S1_BANDS:
        v = df[b].astype(float)
        df[b] = v.where((v > 1e-5) & (v < 5))          # drop zeros / border artefacts
    ws = window_start_for(df["season"], df["year"])
    df["t"] = (dekad_number(df["date"]) - dekad_number(ws)).astype(int)
    df = df[(df.t >= 0) & (df.t < N_DEKADS)]
    return df


def _nd(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a - b) / (a + b)


def add_indices(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["NDVI"] = _nd(df.B08, df.B04)
    df["NDRE"] = _nd(df.B8A, df.B05)            # red-edge: chlorophyll, saturates later than NDVI
    df["NDWI"] = _nd(df.B03, df.B08)            # open water (rice transplanting floods)
    df["LSWI"] = _nd(df.B08, df.B11)            # leaf / soil water
    df["NBR"] = _nd(df.B08, df.B12)             # residue burning, senescence
    with np.errstate(divide="ignore", invalid="ignore"):
        df["EVI"] = (2.5 * (df.B08 - df.B04) / (df.B08 + 6 * df.B04 - 7.5 * df.B02 + 1)).clip(-1, 1)
        df["VV_dB"] = 10 * np.log10(df.VV)
        df["VH_dB"] = 10 * np.log10(df.VH)
        df["VHVV_dB"] = df.VH_dB - df.VV_dB     # cross-pol ratio: volume scattering (canopy)
        df["RVI"] = 4 * df.VH / (df.VV + df.VH)  # radar vegetation index
    return df


def to_cube(df: pd.DataFrame, channels=TS_CHANNELS):
    """Long -> (samples, T, C) float32 array with NaN gaps, plus the sample order and meta table."""
    df = df.sort_values(["sample_id", "t"])
    ids = df.sample_id.drop_duplicates().to_numpy()
    pos = pd.Series(np.arange(len(ids)), index=ids)
    cube = np.full((len(ids), N_DEKADS, len(channels)), np.nan, dtype=np.float32)
    cube[pos[df.sample_id].to_numpy(), df.t.to_numpy()] = df[channels].to_numpy(np.float32)
    meta = (df.drop_duplicates("sample_id").set_index("sample_id")
            .loc[ids, ["label", "season", "source", "year", "DEM"]].reset_index())
    return cube, meta


def fill_gaps(cube: np.ndarray):
    """Linear interpolation along time per sample and channel; edges take the nearest value.
    Returns (filled, observed_mask). Channels that are empty for a sample stay NaN."""
    filled = cube.copy()
    obs = ~np.isnan(cube)
    t = np.arange(cube.shape[1])
    n, _, c = cube.shape
    for i in range(n):
        for j in range(c):
            m = obs[i, :, j]
            if m.all() or not m.any():
                continue
            filled[i, :, j] = np.interp(t, t[m], cube[i, m, j])
    return filled, obs


def smooth(cube: np.ndarray, k: int = 3) -> np.ndarray:
    """Centred moving average along time (after gap filling) to damp residual cloud noise."""
    if k <= 1:
        return cube
    pad = k // 2
    p = np.pad(cube, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    out = np.zeros_like(cube)
    for s in range(k):
        out += p[:, s:s + cube.shape[1]]
    return out / k


def prepare(long_paths=None, min_s2_obs: int = 4):
    """Full preprocessing. Returns cube (N,T,C, gap-filled), obs mask, meta (one row per sample)."""
    df = add_indices(clean_long(load_long(long_paths or DEFAULT_LONG)))
    cube, meta = to_cube(df)
    obs_s2 = (~np.isnan(cube[:, :, TS_CHANNELS.index("NDVI")])).sum(1)
    keep = obs_s2 >= min_s2_obs
    meta["n_s2_obs"] = obs_s2
    cube, meta = cube[keep], meta[keep].reset_index(drop=True)
    filled, obs = fill_gaps(cube)
    # samples whose radar is missing entirely: fill with the season/class-agnostic median per dekad
    for j, ch in enumerate(TS_CHANNELS):
        col = filled[:, :, j]
        if np.isnan(col).any():
            med = np.nanmedian(col, axis=0)
            col[np.isnan(col)] = np.take(med, np.where(np.isnan(col))[1])
    return filled, obs, meta, int((~keep).sum())


def group_holdout(n_or_idx, groups, frac: float, seed: int):
    """Split positions 0..n-1 into (keep, holdout) so that no group is on both sides.
    Falls back to finer groups (if given as a list, tried in order) and finally to a random split
    when there are too few groups (e.g. a fold that is a single 1-degree block)."""
    from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit
    n = n_or_idx if isinstance(n_or_idx, int) else len(n_or_idx)
    pos = np.arange(n)
    for g in (groups if isinstance(groups, list) else [groups]):
        if len(np.unique(g)) >= 5:
            return next(GroupShuffleSplit(1, test_size=frac, random_state=seed).split(pos, groups=g))
    return next(ShuffleSplit(1, test_size=frac, random_state=seed).split(pos))


def fine_block(lon, lat, deg=0.1):
    return (np.floor(np.asarray(lon) / deg).astype(int).astype(str) + "_"
            + np.floor(np.asarray(lat) / deg).astype(int).astype(str))


# ---------------------------------------------------------------------------------------------------------
# Decisions taken after EDA (docs/RETRAINING_PIPELINE_JOURNAL.md §8-§9). Every training script uses these,
# so CatBoost, the deep models and the notebook always see the same classes and the same feature set.
# ---------------------------------------------------------------------------------------------------------
PLANS = {
    # v1 = Colab run 1 (journal §9.1)
    "v1": {
        # rabi: four crops with < 30 samples each are pooled into one "other" class (51 samples together)
        "rabi": {"merge": {"other": ["millet", "sesame", "sorghum", "pea"]}, "drop": []},
        # kharif: lentil (11) and mustard (2) are rabi crops; as kharif labels they are most likely wrong
        "kharif": {"merge": {}, "drop": ["lentil", "mustard"]},
        "exclude_source_contains": [],
        "use_label_cleaning": False,
    },
    # v2 = prepared run 2 (journal §13.5), from the run-1 error analysis; not run (run 1 kept as final)
    "v2": {
        # rabi: lentil (F1 0.07, confused with gram) joins gram as "pulses"; the mixed "other" bag
        # (F1 0.03) is dropped instead of kept as a class
        "rabi": {"merge": {"pulses": ["gram", "lentil"]},
                 "drop": ["other", "millet", "sesame", "sorghum", "pea"]},
        # kharif: sorghum and millet look alike from space (same sowing, similar canopy) -> "millets"
        "kharif": {"merge": {"millets": ["sorghum", "millet"]}, "drop": ["lentil", "mustard"]},
        # Sri Lanka: maha/yala seasons do not fit the Indian rabi/kharif windows; 9 % / 29 % accuracy
        "exclude_source_contains": ["_lka_"],
        # drop AgriFieldNet fields < 0.1 ha (scripts/training/clean_labels.py -> label_cleaning.csv)
        "use_label_cleaning": True,
    },
}
# v1 is the plan of the shipped models (run 1 was chosen as final); v2 is prepared but not run
PLAN_NAME = os.environ.get("WC_PLAN", "v1")
CLASS_PLAN = PLANS[PLAN_NAME]
LABEL_CLEANING_FILE = "label_cleaning.csv"
# features that identify the REGION / DATASET rather than the crop (found in EDA, §8.1):
#   dem       elevation: #1 kharif separator because Pakistan plains / hills / Sri Lanka differ in height
#   n_s2_obs  number of cloud-free dekads: depends on region, year and source, not on the crop
LEAKY_FEATURES = ["dem", "n_s2_obs"]


def apply_class_plan(df: pd.DataFrame, season: str, work: Path | None = None) -> pd.DataFrame:
    """Apply the active plan (env WC_PLAN, default v1): exclude sources, drop cleaned-out samples,
    rename / drop labels. Works on any frame with 'sample_id', 'label', 'season', 'source' columns."""
    df = df.copy()
    for pat in CLASS_PLAN["exclude_source_contains"]:
        df = df[~df.source.str.contains(pat, regex=False)]
    if CLASS_PLAN["use_label_cleaning"]:
        f = Path(work or DEFAULT_WORK) / LABEL_CLEANING_FILE
        if not f.exists():
            raise FileNotFoundError(f"plan {PLAN_NAME} needs {f}: run scripts/training/clean_labels.py first")
        df = df[~df.sample_id.isin(pd.read_csv(f).sample_id)]
    seasons = [season] if season != "all" else ["rabi", "kharif"]
    for s in seasons:
        plan = CLASS_PLAN.get(s, {"merge": {}, "drop": []})
        in_s = df.season == s
        for dst, srcs in plan["merge"].items():
            df.loc[in_s & df.label.isin(srcs), "label"] = dst
        df = df[~(in_s & df.label.isin(plan["drop"]))]
    return df.reset_index(drop=True)


def cv_splits(groups_block, groups_source, y, cv: str, folds: int, seed: int):
    """The ONE place folds are made, so every model is scored on exactly the same test samples
    (needed to compare models and to average their out-of-fold probabilities in an ensemble)."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    idx = np.arange(len(y))
    if cv == "random":
        return list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(idx, y))
    g = np.asarray(groups_block if cv == "block" else groups_source)
    k = min(folds, len(np.unique(g)))
    return list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(idx, y, g))


def unknown_threshold(proba: np.ndarray, y_true: np.ndarray, classes, target: float):
    """Smallest max-probability cut-off whose kept predictions reach the target precision.
    Below it the app should say 'uncertain / unknown crop' instead of guessing.
    Returns (threshold, coverage = share of samples that still get a crop name)."""
    classes = np.asarray(classes)
    pred = classes[proba.argmax(1)]
    conf = proba.max(1)
    correct = pred == np.asarray(y_true)
    for thr in np.arange(0.0, 0.99, 0.01):
        keep = conf >= thr
        if keep.sum() and correct[keep].mean() >= target:
            return float(thr), float(keep.mean())
    return 0.99, float((conf >= 0.99).mean())


def score(y_true, proba, classes, target_precision=0.9) -> dict:
    """The metric block every model writes to metrics.json (so compare.py can line them up)."""
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    classes = np.asarray(classes)
    pred = classes[proba.argmax(1)]
    thr, cov = unknown_threshold(proba, y_true, classes, target_precision)
    return {"accuracy": accuracy_score(y_true, pred), "balanced_accuracy": balanced_accuracy_score(y_true, pred),
            "macro_f1": f1_score(y_true, pred, average="macro"), "n_eval": int(len(y_true)),
            "unknown_threshold": thr, "coverage_at_threshold": cov, "target_precision": target_precision,
            "per_class_f1": dict(zip(classes.tolist(), np.round(
                f1_score(y_true, pred, labels=classes, average=None, zero_division=0), 3).tolist()))}


def confusion_plot(y_true, pred, classes, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, pred, labels=classes, normalize="true")
    fig, ax = plt.subplots(figsize=(1 + 0.6 * len(classes),) * 2)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=60, ha="right")
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j] >= 0.01:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
