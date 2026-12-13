"""
Train a CatBoost crop-type classifier per season on the engineered features, with spatial cross-validation.

Usage:
  python scripts/training/train_catboost.py --season rabi [--work DIR] [--cv block|source|random]
         [--feature-set engineered|presto|hybrid] [--features-file sel.json] [--drop-prefix met_rain]
         [--folds 5] [--min-class 30] [--merge "a,b=c"] [--no-class-plan] [--exclude-source X,Y]
         [--use-location] [--iterations 2000] [--depth 6] [--lr 0.05] [--no-final] [--tag NAME]

Defaults encode the post-EDA decisions (common.py): CLASS_PLAN (rabi "other" class, kharif lentil/mustard
dropped) and LEAKY_FEATURES (dem, n_s2_obs) removed.

Feature sets:
  engineered  the ~800 hand-made features from features.py (default)
  presto      only the 128 Presto embeddings (presto_embed.py) -> the WorldCereal recipe
  hybrid      both

Why spatial CV: neighbouring fields share soil, weather, sowing dates and even the same image pixels'
neighbourhood. A random split puts neighbours in both train and test and reports accuracy the model will
not reach in a new district. 'block' groups samples by 1-degree cell (default); 'source' holds out a whole
dataset/country at a time (hardest, closest to deployment in a new region).

Outputs <work>/models/catboost_<season>_<feature-set>_<cv>[_<tag>]/:
  metrics.json          CV metrics (+ per-class F1), the file compare.py reads
  model.cbm             final model (trained on all data; skipped with --no-final)
  meta.json             classes, feature list, unknown threshold, CV metrics, settings
  oof_predictions.parquet   out-of-fold probabilities per sample (for analysis / calibration)
  report.txt            per-class precision / recall / F1, per-source accuracy
  confusion.png         row-normalised confusion matrix
  importance.csv/.png   feature importance
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from catboost import CatBoostClassifier, Pool  # noqa: E402
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,  # noqa: E402
                             confusion_matrix, f1_score)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DEFAULT_WORK, LEAKY_FEATURES, PLAN_NAME, apply_class_plan, cv_splits, fine_block,  # noqa: E402
                    group_holdout, score, unknown_threshold)

META = ["sample_id", "label", "season", "source", "year", "lon", "lat", "block"]


def load(work: Path, season: str, min_class: int, merge: str, exclude: str, class_plan: bool,
         feature_set: str):
    df = pd.read_parquet(work / "features.parquet")
    if feature_set in ("presto", "hybrid"):
        emb = pd.read_parquet(work / "presto_emb.parquet")
        df = df.merge(emb, on="sample_id", how="inner")
    if season != "all":
        df = df[df.season == season]
    if exclude:
        df = df[~df.source.isin(exclude.split(","))]
    if class_plan:
        df = apply_class_plan(df, season, work)
    for rule in filter(None, merge.split(";")):
        src, dst = rule.split("=")
        df.loc[df.label.isin(src.split(",")), "label"] = dst.strip()
    vc = df.label.value_counts()
    dropped = vc[vc < min_class]
    df = df[df.label.isin(vc[vc >= min_class].index)].reset_index(drop=True)
    return df, dropped


def feature_columns(df: pd.DataFrame, a) -> list[str]:
    cols = [c for c in df.columns if c not in META and pd.api.types.is_numeric_dtype(df[c])]
    is_presto = [c.startswith("presto_") for c in cols]
    if a.feature_set == "presto":
        cols = [c for c, p in zip(cols, is_presto) if p]
    elif a.feature_set == "engineered":
        cols = [c for c, p in zip(cols, is_presto) if not p]
    if a.features_file:                      # a selected subset (select_features.py); presto cols kept
        keep = set(json.loads(Path(a.features_file).read_text())["features"])
        cols = [c for c in cols if c in keep or c.startswith("presto_")]
    drop = set(filter(None, a.drop_features.split(",")))
    prefixes = tuple(filter(None, a.drop_prefix.split(",")))
    cols = [c for c in cols if c not in drop and not (prefixes and c.startswith(prefixes))]
    if a.use_location:
        cols += ["lon", "lat"]
    return cols


def make_model(classes, iterations, seed, early_stop=True, border_count=64, depth=6, lr=0.05, gpu=False):
    extra = {"od_type": "Iter", "od_wait": 150} if early_stop else {}
    if gpu:                                   # Colab T4: same model, trained on the GPU
        extra.update(task_type="GPU", devices="0")
    return CatBoostClassifier(
        loss_function="MultiClass", iterations=iterations, learning_rate=lr, depth=depth,
        l2_leaf_reg=5, border_count=border_count, auto_class_weights="SqrtBalanced", class_names=list(classes),
        random_seed=seed, thread_count=-1, verbose=False, **extra)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(DEFAULT_WORK))
    ap.add_argument("--season", default="rabi", choices=["rabi", "kharif", "all"])
    ap.add_argument("--cv", default="block", choices=["block", "source", "random"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--min-class", type=int, default=30)
    ap.add_argument("--merge", default="", help='e.g. "lentil,gram,pea=pulses;berseem=fodder"')
    ap.add_argument("--exclude-source", default="")
    ap.add_argument("--use-location", action="store_true", help="add lon/lat (can overfit to regions)")
    ap.add_argument("--iterations", type=int, default=2000)
    ap.add_argument("--target-precision", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--border-count", type=int, default=64,
                    help="histogram bins per feature; 254 (CatBoost default) is ~8x slower for little gain")
    ap.add_argument("--feature-set", default="engineered", choices=["engineered", "presto", "hybrid"])
    ap.add_argument("--features-file", default="", help="json {features: [...]} from select_features.py")
    ap.add_argument("--drop-features", default=",".join(LEAKY_FEATURES))
    ap.add_argument("--drop-prefix", default="", help="e.g. met_rain to test the rain leak")
    ap.add_argument("--no-class-plan", action="store_true")
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--no-final", action="store_true", help="CV only (ablations)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--gpu", action="store_true", help="train on a CUDA GPU (Colab)")
    a = ap.parse_args()

    work = Path(a.work)
    name = f"catboost_{a.season}_{a.feature_set}_{a.cv}" + (f"_{a.tag}" if a.tag else "")
    out = work / "models" / name
    out.mkdir(parents=True, exist_ok=True)
    df, dropped = load(work, a.season, a.min_class, a.merge, a.exclude_source, not a.no_class_plan,
                       a.feature_set)
    if len(dropped):
        print("dropped small classes:", dropped.to_dict())
    feats = feature_columns(df, a)
    classes = np.array(sorted(df.label.unique()))
    print(f"{len(df)} samples, {len(classes)} classes, {len(feats)} features, cv={a.cv}")
    print(df.label.value_counts().to_string())

    X, y = df[feats], df.label.to_numpy()
    fine = fine_block(df.lon, df.lat)
    oof = np.full((len(df), len(classes)), np.nan)
    best_its = []
    fold_of = np.full(len(df), -1)
    seen = np.zeros(len(df), bool)       # was this sample's class present in its training fold?
    t_start = time.time()
    for k, (tr, te) in enumerate(cv_splits(df.block, df.source, y, a.cv, a.folds, a.seed)):
        fold_of[te] = k
        seen[te] = np.isin(y[te], np.unique(y[tr]))
        # early stopping on a held-out part of the TRAINING fold (grouped), never on the test fold
        fit_i, es_i = group_holdout(len(tr), [df.block.to_numpy()[tr], fine[tr]], 0.15, a.seed)
        m = make_model(classes, a.iterations, a.seed, border_count=a.border_count, depth=a.depth, lr=a.lr,
                       gpu=a.gpu)
        m.fit(Pool(X.iloc[tr[fit_i]], y[tr[fit_i]]), eval_set=Pool(X.iloc[tr[es_i]], y[tr[es_i]]),
              use_best_model=True)
        best_its.append(m.get_best_iteration() or a.iterations)
        oof[te] = m.predict_proba(X.iloc[te])
        f1 = f1_score(y[te], classes[oof[te].argmax(1)], average="macro")
        print(f"fold {k}: test {len(te)} samples, best it {best_its[-1]}, macro-F1 {f1:.3f}")

    ok = ~np.isnan(oof).any(1)
    pred = classes[oof[ok].argmax(1)]
    yt = y[ok]
    metrics = {"accuracy": accuracy_score(yt, pred), "balanced_accuracy": balanced_accuracy_score(yt, pred),
               "macro_f1": f1_score(yt, pred, average="macro"), "n_eval": int(ok.sum())}
    thr, cov = unknown_threshold(oof[ok], yt, classes, a.target_precision)
    metrics.update({"unknown_threshold": thr, "coverage_at_threshold": cov,
                    "target_precision": a.target_precision, "n_features": len(feats),
                    "cv_seconds": round(time.time() - t_start),
                    "per_class_f1": dict(zip(classes.tolist(),
                                             np.round(f1_score(yt, pred, labels=classes, average=None), 3).tolist())),
                    "model": name, "feature_set": a.feature_set, "cv": a.cv, "season": a.season,
                    "plan": PLAN_NAME if not a.no_class_plan else "none"})
    # source CV: a held-out dataset may contain crops no other dataset has -> impossible to predict.
    # Also report the score on the samples whose crop WAS in the training fold.
    s_ok = ok & seen
    if s_ok.sum() < ok.sum() and s_ok.any():
        ms = score(y[s_ok], oof[s_ok], classes, a.target_precision)
        metrics.update({"seen_share": float(s_ok.sum() / ok.sum()), "accuracy_seen": ms["accuracy"],
                        "macro_f1_seen": ms["macro_f1"]})
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_class_f1"}, indent=1))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")

    rep = classification_report(yt, pred, digits=3, zero_division=0)
    per_src = (pd.DataFrame({"source": df.source[ok], "ok": pred == yt}).groupby("source").ok
               .agg(["mean", "size"]).rename(columns={"mean": "accuracy", "size": "n"}))
    (out / "report.txt").write_text(f"season={a.season} cv={a.cv}\n{json.dumps(metrics, indent=1)}\n\n{rep}\n"
                                    f"per source:\n{per_src.to_string()}\n", encoding="utf-8")
    print(rep)
    print(per_src.to_string())

    cm = confusion_matrix(yt, pred, labels=classes, normalize="true")
    fig, ax = plt.subplots(figsize=(1 + 0.6 * len(classes),) * 2)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=60, ha="right")
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j] >= 0.01:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{a.season} ({a.cv} CV), recall per row")
    fig.tight_layout(); fig.savefig(out / "confusion.png", dpi=120); plt.close(fig)

    o = df[["sample_id", "label", "source", "block"]].copy()
    o["fold"] = fold_of
    o[[f"p_{c}" for c in classes]] = oof
    o.to_parquet(out / "oof_predictions.parquet")
    if a.no_final:
        print("CV only ->", out)
        return 0

    # final model on everything, with the CV-median number of trees (+10 %: more data)
    n_it = int(np.median(best_its) * 1.1) + 1
    final = make_model(classes, n_it, a.seed, early_stop=False, border_count=a.border_count, depth=a.depth,
                       lr=a.lr, gpu=a.gpu)
    final.fit(Pool(X, y))
    final.save_model(str(out / "model.cbm"))
    imp = pd.Series(final.get_feature_importance(), index=feats).sort_values(ascending=False)
    imp.to_csv(out / "importance.csv", header=["importance"])
    fig, ax = plt.subplots(figsize=(8, 9))
    imp.head(30)[::-1].plot.barh(ax=ax); ax.set_title("feature importance (top 30)")
    fig.tight_layout(); fig.savefig(out / "importance.png", dpi=110); plt.close(fig)

    meta = {"season": a.season, "classes": classes.tolist(), "features": feats, "iterations": n_it,
            "cv": a.cv, "metrics": metrics, "merge": a.merge, "excluded_sources": a.exclude_source,
            "class_plan": "none" if a.no_class_plan else PLAN_NAME, "feature_set": a.feature_set,
            "dropped_features": a.drop_features, "dropped_prefix": a.drop_prefix,
            "depth": a.depth, "learning_rate": a.lr,
            "dropped_classes": {k: int(v) for k, v in dropped.items()}, "use_location": a.use_location,
            "n_train": len(df), "class_counts": df.label.value_counts().to_dict()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("model ->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
