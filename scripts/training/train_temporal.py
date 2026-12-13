"""
Deep temporal crop classifier (PyTorch) on the per-dekad tensor from features.py.

Usage:
  python scripts/training/train_temporal.py --season rabi [--arch tempcnn|transformer] [--cv block|source]
         [--folds 5] [--epochs 80] [--drop-channels RAIN] [--no-class-plan] [--no-final] [--work DIR]

Data: cube.npz x (N, 27 dekads, C channels: 10 S2 bands, 6 indices, VV/VH dB, VH/VV, RVI, GDD, rain, hot days)
plus one extra channel = 1 where the optical value was really observed (0 = interpolated through clouds), so
the network can learn to trust interpolated dekads less.

Evaluation: the SAME spatial folds as train_catboost.py (common.cv_splits), so the out-of-fold
probabilities of both models line up sample by sample (-> compare.py, ensemble). Inside each training fold
15 % of the blocks are held out for early stopping. The final model is trained on all samples for the
median best epoch count. Augmentation: per-sample random time shift of +-max_shift dekads (sowing dates
vary; --max-shift, default 1), Gaussian noise, and
random masking of dekads (simulates extra clouds).

Architectures:
  tempcnn      3 x (Conv1d k=5 + BN + ReLU + dropout) -> dense. Pelletier et al. 2019; strong and fast.
  transformer  linear embedding + learned positional encoding + 3 encoder layers + attention pooling
               (close to L-TAE / Presto-style temporal attention, small enough for CPU).

Outputs <work>/models/<arch>_<season>_<cv>[_<tag>]/: model.pt (weights + normalisation + classes + channels),
metrics.json, oof_predictions.parquet, report.txt, confusion.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import classification_report, f1_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DEFAULT_WORK, PLAN_NAME, apply_class_plan, confusion_plot, cv_splits, fine_block,  # noqa: E402
                    group_holdout, score)


from temporal_nets import TempCNN, TemporalTransformer  # noqa: E402  (shared with the inference service)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def augment(xb: torch.Tensor, max_shift: int = 1) -> torch.Tensor:
    """Per-sample random time shift of up to +-max_shift dekads (edges repeated), noise, dekad dropout.
    Run 1 used one +-1 shift for the whole batch; run 2 found that Pakistan rice peaks ~4 dekads apart
    between its two 1-degree blocks, so a larger, per-sample shift teaches 'shape, not calendar date'."""
    if max_shift > 0:
        B, T, C = xb.shape
        s = torch.randint(-max_shift, max_shift + 1, (B, 1), device=xb.device)
        idx = (torch.arange(T, device=xb.device)[None, :] - s).clamp(0, T - 1)
        xb = torch.gather(xb, 1, idx[:, :, None].expand(B, T, C))
    xb = xb + 0.03 * torch.randn_like(xb)
    drop = torch.rand(xb.shape[0], xb.shape[1], 1, device=xb.device) < 0.1
    return torch.where(drop, torch.zeros_like(xb), xb)


def train_one(x, y, tr, va, n_cls, a, epochs, log=print):
    """Train one network on rows tr (early stopping on va if given). Returns (net, med, iqr, best_epoch)."""
    # robust per-channel normalisation from the training rows only (median / IQR; the OBS flag stays 0/1)
    flat = x[tr].reshape(-1, x.shape[2])
    med = np.median(flat, 0)
    iqr = np.subtract(*np.percentile(flat, [75, 25], 0))
    iqr[iqr < 1e-6] = 1.0
    med[-1], iqr[-1] = 0.0, 1.0
    X = torch.from_numpy(np.clip((x - med) / iqr, -10, 10).astype(np.float32)).to(DEVICE)
    Y = torch.from_numpy(y).long().to(DEVICE)
    cnt = np.bincount(y[tr], minlength=n_cls).astype(float)
    w = torch.tensor((cnt.max() / np.maximum(cnt, 1)) ** 0.5, dtype=torch.float32).to(DEVICE)  # sqrt-balanced
    T, C = x.shape[1], x.shape[2]
    net = (TempCNN if a.arch == "tempcnn" else TemporalTransformer)(C, n_cls, T).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=epochs * int(np.ceil(len(tr) / a.batch)))
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)

    def predict(ix):
        net.eval()
        with torch.no_grad():
            return torch.cat([torch.softmax(net(X[ix[i:i + 1024]]), 1) for i in range(0, len(ix), 1024)]).cpu().numpy()

    best, best_state, best_ep, bad = -1.0, None, epochs, 0
    for ep in range(epochs):
        net.train()
        perm = tr[np.random.permutation(len(tr))]
        for i in range(0, len(perm), a.batch):
            b = perm[i:i + a.batch]
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss = lossf(net(augment(X[b].clone(), a.max_shift)), Y[b])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
        if va is None:
            continue
        f1 = f1_score(y[va], predict(va).argmax(1), average="macro")
        if f1 > best:
            best, best_ep, bad = f1, ep + 1, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
        if bad >= a.patience:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
        log(f"   best epoch {best_ep}, val macro-F1 {best:.3f}")
    net.predict = predict
    return net, med, iqr, best_ep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(DEFAULT_WORK))
    ap.add_argument("--season", default="rabi", choices=["rabi", "kharif", "all"])
    ap.add_argument("--arch", default="tempcnn", choices=["tempcnn", "transformer"])
    ap.add_argument("--cv", default="block", choices=["block", "source", "random"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--min-class", type=int, default=30)
    ap.add_argument("--merge", default="")
    ap.add_argument("--no-class-plan", action="store_true")
    ap.add_argument("--drop-channels", default="", help="e.g. RAIN (weather-source leak test)")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--max-shift", type=int, default=1, help="time-shift augmentation, +-dekads per sample")
    ap.add_argument("--target-precision", type=float, default=0.9)
    ap.add_argument("--no-final", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(max(1, (torch.get_num_threads())))

    work = Path(a.work)
    name = f"{a.arch}_{a.season}_{a.cv}" + (f"_{a.tag}" if a.tag else "")
    out = work / "models" / name
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(work / "cube.npz")
    channels = list(z["channels"])
    meta = pd.read_parquet(work / "features.parquet",
                           columns=["sample_id", "label", "season", "source", "block", "lon", "lat"])
    meta = meta.set_index("sample_id").loc[z["sample_id"]].reset_index()
    meta["row"] = np.arange(len(meta))
    if a.season != "all":
        meta = meta[meta.season == a.season]
    if not a.no_class_plan:
        meta = apply_class_plan(meta, a.season, work)
    for rule in filter(None, a.merge.split(";")):
        src, dst = rule.split("=")
        meta.loc[meta.label.isin(src.split(",")), "label"] = dst.strip()
    vc = meta.label.value_counts()
    m = meta[meta.label.isin(vc[vc >= a.min_class].index)].reset_index(drop=True)
    rows = m.row.to_numpy()
    use = [i for i, c in enumerate(channels) if c not in set(filter(None, a.drop_channels.split(",")))]
    obs_flag = z["obs"][rows][:, :, [channels.index("NDVI")]].astype(np.float32)
    x = np.concatenate([z["x"][rows][:, :, use], obs_flag], axis=2)
    channels = [channels[i] for i in use] + ["OBS"]
    classes = np.array(sorted(m.label.unique()))
    y = np.searchsorted(classes, m.label.to_numpy())
    print(f"{len(m)} samples, {len(classes)} classes, tensor {x.shape}, device {DEVICE}, channels {channels}")

    g, gf = m.block.to_numpy(), fine_block(m.lon, m.lat)
    oof = np.full((len(m), len(classes)), np.nan)
    fold_of = np.full(len(m), -1)
    seen = np.zeros(len(m), bool)
    best_eps = []
    t0 = time.time()
    for k, (tr_all, te) in enumerate(cv_splits(m.block, m.source, m.label.to_numpy(), a.cv, a.folds, a.seed)):
        fold_of[te] = k
        seen[te] = np.isin(y[te], np.unique(y[tr_all]))
        fi, vi = group_holdout(len(tr_all), [g[tr_all], gf[tr_all]], 0.15, a.seed)
        net, med, iqr, be = train_one(x, y, tr_all[fi], tr_all[vi], len(classes), a, a.epochs)
        best_eps.append(be)
        oof[te] = net.predict(te)
        print(f"fold {k}: test {len(te)}, macro-F1 {f1_score(y[te], oof[te].argmax(1), average='macro'):.3f} "
              f"({time.time() - t0:.0f}s)")

    ok = ~np.isnan(oof).any(1)
    yt = classes[y[ok]]
    metrics = score(yt, oof[ok], classes, a.target_precision)
    metrics.update({"model": name, "feature_set": "timeseries", "cv": a.cv, "season": a.season,
                    "cv_seconds": round(time.time() - t0), "channels": channels,
                    "max_shift": a.max_shift, "plan": PLAN_NAME if not a.no_class_plan else "none"})
    s_ok = ok & seen
    if s_ok.sum() < ok.sum() and s_ok.any():
        ms = score(classes[y[s_ok]], oof[s_ok], classes, a.target_precision)
        metrics.update({"seen_share": float(s_ok.sum() / ok.sum()), "accuracy_seen": ms["accuracy"],
                        "macro_f1_seen": ms["macro_f1"]})
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("per_class_f1", "channels")}, indent=1))
    pred = classes[oof[ok].argmax(1)]
    rep = classification_report(yt, pred, digits=3, zero_division=0)
    per_src = (pd.DataFrame({"source": m.source[ok], "ok": pred == yt}).groupby("source").ok
               .agg(["mean", "size"]).rename(columns={"mean": "accuracy", "size": "n"}))
    print(rep); print(per_src.to_string())
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    (out / "report.txt").write_text(f"{name}\n{json.dumps(metrics, indent=1)}\n\n{rep}\nper source:\n"
                                    f"{per_src.to_string()}\n", encoding="utf-8")
    confusion_plot(yt, pred, classes, f"{a.arch} {a.season} ({a.cv} CV), recall per row", out / "confusion.png")
    o = m[["sample_id", "label", "source", "block"]].copy()
    o["fold"] = fold_of
    o[[f"p_{c}" for c in classes]] = oof
    o.to_parquet(out / "oof_predictions.parquet")
    if a.no_final:
        print("CV only ->", out)
        return 0

    n_ep = int(np.median(best_eps) * 1.1) + 1
    print(f"final model on all {len(m)} samples, {n_ep} epochs")
    net, med, iqr, _ = train_one(x, y, np.arange(len(m)), None, len(classes), a, n_ep)
    torch.save({"state_dict": {k: v.cpu() for k, v in net.state_dict().items()}, "arch": a.arch, "classes": classes.tolist(), "channels": channels,
                "median": med, "iqr": iqr, "T": x.shape[1], "season": a.season, "epochs": n_ep,
                "class_plan": PLAN_NAME if not a.no_class_plan else "none", "max_shift": a.max_shift,
                "metrics": metrics}, out / "model.pt")
    print("model ->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
