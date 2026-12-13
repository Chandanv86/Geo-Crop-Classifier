"""
Feature selection for the CatBoost model, done so the score is NOT fooled by the selection itself.

Usage:
  python scripts/training/select_features.py --season rabi [--folds 3] [--ks 50,100,200,400]

Three steps (journal §10):
  1. Group ablation  - train without one feature family at a time (per-dekad values, statistics, phenology,
                       peak-aligned, radar summary, weather). If the score goes UP without a family, that
                       family is noise or a leak; if it drops a lot, it carries real signal.
  2. Correlation prune - many columns are near copies (NDVI_t10 vs NDVI_t11 after smoothing, B8 vs B8A).
                       Walk the features from most to least important and drop any whose |Pearson r| with an
                       already kept one is > 0.98.
  3. Top-K curve     - keep only the K most important survivors and measure. IMPORTANT: importance is
                       computed inside each training fold, never on the test fold; ranking on all data and
                       then testing would leak the test labels into the choice of features.

Fast settings (lr 0.1, early stopping, 3 folds) because only the RELATIVE ranking matters here.
Writes <work>/selection/<season>/: ablation.csv, topk.csv, selected_features.json (the K with the best
macro-F1, or the smallest K within 0.005 of the best - fewer features = faster, more robust model).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULT_WORK, LEAKY_FEATURES, cv_splits, fine_block, group_holdout  # noqa: E402
from train_catboost import load, make_model  # noqa: E402

META = ["sample_id", "label", "season", "source", "year", "lon", "lat", "block"]
GPU = False
ITERS = 1500
GROUPS = {
    "per_dekad": lambda c: "_t" in c and c.split("_t")[-1].isdigit(),
    "season_stats": lambda c: c.endswith(("_mean", "_std", "_min", "_max", "_p10", "_p90", "_tmax", "_tmin")),
    "phenology": lambda c: c.startswith("ph_"),
    "peak_aligned": lambda c: c.startswith("pk_"),
    "radar_summary": lambda c: c.startswith("sar_"),
    "weather": lambda c: c.startswith("met_"),
}


def quick_cv(df, feats, classes, splits, seed, k_top=None, imp_cache=None):
    """Macro-F1 over folds. With k_top: rank features on the training fold, keep the top k, refit."""
    y = df.label.to_numpy()
    fine = fine_block(df.lon, df.lat)
    pred = np.empty(len(df), dtype=object)
    for f, (tr, te) in enumerate(splits):
        use = feats
        if k_top is not None:
            use = imp_cache[f][:k_top]
        fi, ei = group_holdout(len(tr), [df.block.to_numpy()[tr], fine[tr]], 0.15, seed)
        m = make_model(classes, ITERS, seed, lr=0.1, gpu=GPU)
        X = df[use]
        m.fit(Pool(X.iloc[tr[fi]], y[tr[fi]]), eval_set=Pool(X.iloc[tr[ei]], y[tr[ei]]), use_best_model=True)
        pred[te] = np.asarray(m.predict(X.iloc[te])).ravel()
    return f1_score(y, pred.astype(str), average="macro")


def prune_correlated(X: pd.DataFrame, order: list[str], thr=0.98) -> list[str]:
    corr = np.abs(np.corrcoef(np.nan_to_num(X[order].to_numpy(np.float64)), rowvar=False))
    kept_idx = []
    for i in range(len(order)):
        if not kept_idx or corr[i, kept_idx].max() <= thr:
            kept_idx.append(i)
    return [order[i] for i in kept_idx]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(DEFAULT_WORK))
    ap.add_argument("--season", default="rabi", choices=["rabi", "kharif"])
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--ks", default="50,100,200,300,400")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--iterations", type=int, default=1500)
    a = ap.parse_args()
    global GPU, ITERS
    GPU, ITERS = a.gpu, a.iterations
    work = Path(a.work)
    out = work / "selection" / a.season
    out.mkdir(parents=True, exist_ok=True)

    df, _ = load(work, a.season, 30, "", "", True, "engineered")
    feats = [c for c in df.columns if c not in META and c not in LEAKY_FEATURES
             and pd.api.types.is_numeric_dtype(df[c])]
    classes = np.array(sorted(df.label.unique()))
    splits = cv_splits(df.block, df.source, df.label.to_numpy(), "block", a.folds, a.seed)
    print(f"{a.season}: {len(df)} samples, {len(feats)} features, {len(classes)} classes")
    t0 = time.time()

    # ---- 1. group ablation ------------------------------------------------------------------------------
    if not a.skip_ablation:
        rows = [{"setting": "all", "n_features": len(feats), "macro_f1": quick_cv(df, feats, classes, splits, a.seed)}]
        print(f"all: {rows[0]['macro_f1']:.4f} ({time.time() - t0:.0f}s)")
        for g, rule in GROUPS.items():
            use = [c for c in feats if not rule(c)]
            r = quick_cv(df, use, classes, splits, a.seed)
            rows.append({"setting": f"without {g}", "n_features": len(use), "macro_f1": r,
                         "delta": r - rows[0]["macro_f1"]})
            print(f"without {g:14s} ({len(feats) - len(use):3d} cols): {r:.4f}  "
                  f"delta {r - rows[0]['macro_f1']:+.4f} ({time.time() - t0:.0f}s)")
        pd.DataFrame(rows).to_csv(out / "ablation.csv", index=False)

    # ---- 2+3. importance ranking per training fold, correlation prune, top-K ----------------------------
    y = df.label.to_numpy()
    fine = fine_block(df.lon, df.lat)
    ranked = []
    for f, (tr, _) in enumerate(splits):
        fi, ei = group_holdout(len(tr), [df.block.to_numpy()[tr], fine[tr]], 0.15, a.seed)
        m = make_model(classes, ITERS, a.seed, lr=0.1, gpu=GPU)
        m.fit(Pool(df[feats].iloc[tr[fi]], y[tr[fi]]), eval_set=Pool(df[feats].iloc[tr[ei]], y[tr[ei]]),
              use_best_model=True)
        order = list(pd.Series(m.get_feature_importance(), index=feats).sort_values(ascending=False).index)
        ranked.append(prune_correlated(df.iloc[tr], order))
        print(f"fold {f}: {len(ranked[-1])} features left after correlation pruning ({time.time() - t0:.0f}s)")
    ks = [int(k) for k in a.ks.split(",")]
    res = []
    for k in ks:
        r = quick_cv(df, feats, classes, splits, a.seed, k_top=k, imp_cache=ranked)
        res.append({"k": k, "macro_f1": r})
        print(f"top-{k}: {r:.4f} ({time.time() - t0:.0f}s)")
    res = pd.DataFrame(res)
    res.to_csv(out / "topk.csv", index=False)

    best = res.macro_f1.max()
    k_star = int(res[res.macro_f1 >= best - 0.005].k.min())
    # the final list is ranked on ALL samples (that is fine now: K was chosen with fold-internal ranking)
    fi, ei = group_holdout(len(df), [df.block.to_numpy(), fine], 0.15, a.seed)
    m = make_model(classes, ITERS, a.seed, lr=0.1, gpu=GPU)
    m.fit(Pool(df[feats].iloc[fi], y[fi]), eval_set=Pool(df[feats].iloc[ei], y[ei]), use_best_model=True)
    order = list(pd.Series(m.get_feature_importance(), index=feats).sort_values(ascending=False).index)
    sel = prune_correlated(df, order)[:k_star]
    groups = {g: sum(rule(c) for c in sel) for g, rule in GROUPS.items()}
    (out / "selected_features.json").write_text(json.dumps(
        {"season": a.season, "k": k_star, "best_macro_f1_quick": best, "groups": groups, "features": sel},
        indent=1), encoding="utf-8")
    print(f"selected K={k_star} -> {out / 'selected_features.json'}; groups {groups}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
