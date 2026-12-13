"""
Line up every trained model and build the ensemble.

Usage:
  python scripts/training/compare.py [--work DIR] [--ensemble rabi:catboost_rabi_hybrid_block+tempcnn_rabi_block ...]

1. Reads every <work>/models/*/metrics.json -> comparison.csv / comparison.md (one row per model run).
2. Ensemble: averages the out-of-fold probabilities of two (or more) models trained on the SAME folds
   (common.cv_splits guarantees that) and scores the average exactly like a single model.
   A CatBoost on engineered features and a CNN on the raw time series make different mistakes, so their
   average is usually better than either. Two weightings are reported:
     w = 0.5          honest (nothing tuned on the test folds)
     best w (0..1)    picked on the same out-of-fold predictions -> slightly optimistic; reported for
                      information, the app uses 0.5 unless the gain is clear.
   The ensemble's own metrics.json is written to models/ensemble_<season>_<cv>/ so it appears in the table.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULT_WORK, confusion_plot, score  # noqa: E402

COLS = ["season", "cv", "model", "feature_set", "n_features", "accuracy", "balanced_accuracy", "macro_f1",
        "unknown_threshold", "coverage_at_threshold", "n_eval", "cv_seconds",
        "macro_f1_seen", "seen_share"]


def load_oof(work: Path, name: str):
    o = pd.read_parquet(work / "models" / name / "oof_predictions.parquet").set_index("sample_id")
    return o


def ensemble(work: Path, season: str, names: list[str], cv: str):
    oofs = [load_oof(work, n) for n in names]
    ids = oofs[0].index
    for o in oofs[1:]:
        ids = ids.intersection(o.index)
    pcols = sorted(set.intersection(*[{c for c in o.columns if c.startswith("p_")} for o in oofs]))
    classes = np.array([c[2:] for c in pcols])
    P = [o.loc[ids, pcols].to_numpy(float) for o in oofs]
    y = oofs[0].loc[ids, "label"].to_numpy()
    ok = ~np.isnan(np.stack(P)).any((0, 2))
    res = {}
    if len(P) == 2:
        grid = {w: score(y[ok], w * P[0][ok] + (1 - w) * P[1][ok], classes)["macro_f1"]
                for w in np.round(np.arange(0, 1.01, 0.1), 1)}
        w_best = max(grid, key=grid.get)
        res["weight_grid_macro_f1"] = {str(k): round(v, 4) for k, v in grid.items()}
        res["best_w_first_model"] = float(w_best)
        res["macro_f1_best_w"] = grid[w_best]
    avg = np.mean(P, axis=0)
    m = score(y[ok], avg[ok], classes)
    name = f"ensemble_{season}_{cv}"
    m.update({"model": name, "feature_set": "+".join(names), "cv": cv, "season": season,
              "n_features": None, "cv_seconds": None, **res})
    out = work / "models" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    confusion_plot(y[ok], classes[avg[ok].argmax(1)], classes, f"ensemble {season} ({cv} CV)", out / "confusion.png")
    o = oofs[0].loc[ids, ["label", "source", "block", "fold"]].copy()
    o[pcols] = avg
    o.reset_index().to_parquet(out / "oof_predictions.parquet")
    print(f"{name}: macro-F1 {m['macro_f1']:.4f} (w=0.5)"
          + (f", best w={res['best_w_first_model']} -> {res['macro_f1_best_w']:.4f}" if res else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(DEFAULT_WORK))
    ap.add_argument("--ensemble", nargs="*", default=[],
                    help="season:modelA+modelB[:cv]  e.g. rabi:catboost_rabi_hybrid_block+tempcnn_rabi_block")
    a = ap.parse_args()
    work = Path(a.work)
    for spec in a.ensemble:
        parts = spec.split(":")
        ensemble(work, parts[0], parts[1].split("+"), parts[2] if len(parts) > 2 else "block")

    rows = []
    for f in sorted((work / "models").glob("*/metrics.json")):
        m = json.loads(f.read_text())
        rows.append({c: m.get(c) for c in COLS})
    t = pd.DataFrame(rows).sort_values(["season", "cv", "macro_f1"], ascending=[True, True, False])
    t.to_csv(work / "models" / "comparison.csv", index=False)
    md = ["| season | cv | model | features | n_feat | accuracy | bal. acc | macro-F1 | macro-F1 (seen classes) "
          "| unknown thr | coverage |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        fs = r.feature_set if len(str(r.feature_set)) < 30 else "ensemble"
        md.append(f"| {r.season} | {r.cv} | {r.model} | {fs} | {'' if pd.isna(r.n_features) else int(r.n_features)} "
                  f"| {r.accuracy:.3f} | {r.balanced_accuracy:.3f} | **{r.macro_f1:.3f}** | "
                  f"{'' if pd.isna(r.macro_f1_seen) else f'{r.macro_f1_seen:.3f} ({r.seen_share:.0%})'} | "
                  f"{r.unknown_threshold:.2f} | {r.coverage_at_threshold:.0%} |")
    (work / "models" / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
