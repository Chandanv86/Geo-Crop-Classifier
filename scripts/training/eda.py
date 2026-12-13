"""
Exploratory data analysis of the extracted training set. Run after features.py.

Usage:
  python scripts/training/eda.py [--work external_data/training]

Writes <work>/eda/:
  summary.md                 counts, missing data, class balance warnings, top separating features
  01_class_counts.png        samples per label, per season, coloured by source
  02_map.png                 where the samples are
  03_cloud_gaps.png          share of cloud-free optical dekads through the season; obs histogram
  04_curves_<season>.png     median +- IQR of NDVI, NDRE, LSWI, VH dB, VH/VV, GDD per class over the season
  05_phenology_<season>.png  box plots: peak dekad, green-up dekad, peak NDVI, GDD at peak, VH minimum
  06_top_features_<season>.png  ANOVA F-score of the 25 most class-separating features
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_selection import f_classif  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULT_WORK, N_DEKADS  # noqa: E402

MIN_CLASS = 30
CURVES = ["NDVI", "NDRE", "LSWI", "VH_dB", "VHVV_dB"]
META_COLS = {"sample_id", "label", "season", "source", "year", "lon", "lat", "block"}


def season_axis_labels(season: str):
    start = pd.Timestamp("2021-09-01" if season == "rabi" else "2021-04-01")
    return [(start + pd.DateOffset(days=10 * t)).strftime("%b") if t % 3 == 0 else "" for t in range(N_DEKADS)]


def colors_for(labels):
    cmap = plt.get_cmap("tab20")
    return {l: cmap(i % 20) for i, l in enumerate(sorted(labels))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(DEFAULT_WORK))
    a = ap.parse_args()
    work = Path(a.work)
    out = work / "eda"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(work / "features.parquet")
    cube = np.load(work / "cube.npz")
    chans = list(cube["channels"])
    obs_ndvi = cube["obs"][:, :, chans.index("NDVI")]
    cols = colors_for(df.label.unique())
    md = ["# Training data EDA", "", f"Samples: **{len(df)}**, labels: {df.label.nunique()}, "
          f"sources: {df.source.nunique()}, seasons: {', '.join(sorted(df.season.unique()))}", ""]

    # 1 class counts
    ct = df.pivot_table(index=["season", "label"], columns="source", values="sample_id", aggfunc="count", fill_value=0)
    md += ["## Samples per class", "", "```", ct.assign(total=ct.sum(1)).to_string(), "```", ""]
    small = ct.sum(1)[ct.sum(1) < MIN_CLASS]
    if len(small):
        md += [f"**Too few samples (< {MIN_CLASS})** - merge, drop, or expect weak results: "
               + ", ".join(f"{s}/{l} ({n})" for (s, l), n in small.items()), ""]
    seasons = sorted(df.season.unique())
    fig, axes = plt.subplots(1, len(seasons), figsize=(7 * len(seasons), 5), squeeze=False)
    for ax, s in zip(axes[0], seasons):
        c = ct.loc[s]
        c.loc[c.sum(axis=1).sort_values().index].plot.barh(stacked=True, ax=ax, legend=ax is axes[0][-1])
        ax.set_title(f"{s}: samples per label"); ax.set_xlabel("samples")
    fig.tight_layout(); fig.savefig(out / "01_class_counts.png", dpi=110); plt.close(fig)

    # 2 map
    fig, ax = plt.subplots(figsize=(8, 8))
    for l, g in df.groupby("label"):
        ax.scatter(g.lon, g.lat, s=3, color=cols[l], label=l)
    ax.set_aspect("equal"); ax.legend(markerscale=4, fontsize=7, ncol=2); ax.set_title("sample locations")
    fig.savefig(out / "02_map.png", dpi=110); plt.close(fig)

    # 3 clouds
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5))
    for (s, src), idx in df.groupby(["season", "source"]).groups.items():
        a1.plot(obs_ndvi[df.index.get_indexer(idx)].mean(0), label=f"{s} / {src}")
    a1.set_ylim(0, 1); a1.set_xlabel("dekad of season window"); a1.set_ylabel("share cloud-free")
    a1.legend(fontsize=7); a1.set_title("optical data availability")
    a2.hist(df.n_s2_obs, bins=range(0, N_DEKADS + 2)); a2.set_xlabel("cloud-free dekads per sample")
    fig.tight_layout(); fig.savefig(out / "03_cloud_gaps.png", dpi=110); plt.close(fig)
    md += ["## Data gaps", "", f"Cloud-free optical dekads per sample: median {df.n_s2_obs.median():.0f} "
           f"of {N_DEKADS}, 10th percentile {df.n_s2_obs.quantile(.1):.0f}.",
           "Weather missing for " f"{df.met_gdd_total.isna().mean():.1%} of samples.", ""]

    for s in seasons:
        d = df[df.season == s]
        keep = d.label.value_counts()
        d = d[d.label.isin(keep[keep >= 5].index)]
        xl = season_axis_labels(s)
        # 4 curves
        fig, axes = plt.subplots(2, 3, figsize=(17, 9))
        for ax, ch in zip(axes.flat, CURVES + ["GDD"]):
            for l, g in d.groupby("label"):
                if ch == "GDD":
                    j = chans.index("GDD")
                    v = np.cumsum(cube["x"][df.index.get_indexer(g.index), :, j], axis=1)
                else:
                    v = g[[f"{ch}_t{t:02d}" for t in range(N_DEKADS)]].to_numpy()
                q = np.nanpercentile(v, [25, 50, 75], axis=0)
                ax.plot(q[1], color=cols[l], label=f"{l} ({len(g)})")
                ax.fill_between(range(N_DEKADS), q[0], q[2], color=cols[l], alpha=0.12)
            ax.set_title(ch if ch != "GDD" else "cumulative GDD (deg C day)")
            ax.set_xticks(range(N_DEKADS)); ax.set_xticklabels(xl, fontsize=8)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle(f"{s}: median and inter-quartile range per class")
        fig.tight_layout(); fig.savefig(out / f"04_curves_{s}.png", dpi=110); plt.close(fig)

        # 5 phenology
        ph = ["ph_t_peak", "ph_t_sos", "ph_peak", "met_gdd_at_peak", "sar_vh_min", "ph_len"]
        fig, axes = plt.subplots(2, 3, figsize=(17, 9))
        labs = sorted(d.label.unique())
        for ax, f in zip(axes.flat, ph):
            ax.boxplot([d.loc[d.label == l, f].dropna() for l in labs], showfliers=False)
            ax.set_xticks(range(1, len(labs) + 1)); ax.set_xticklabels(labs, rotation=60, fontsize=8)
            ax.set_title(f)
        fig.tight_layout(); fig.savefig(out / f"05_phenology_{s}.png", dpi=110); plt.close(fig)

        # 6 separability
        fcols = [c for c in d.columns if c not in META_COLS and pd.api.types.is_numeric_dtype(d[c])]
        X = d[fcols].fillna(d[fcols].median()).fillna(0)
        F, _ = f_classif(X, d.label)
        top = pd.Series(F, index=fcols).replace([np.inf], np.nan).dropna().sort_values(ascending=False).head(25)
        fig, ax = plt.subplots(figsize=(8, 8))
        top[::-1].plot.barh(ax=ax); ax.set_title(f"{s}: most class-separating features (ANOVA F)")
        fig.tight_layout(); fig.savefig(out / f"06_top_features_{s}.png", dpi=110); plt.close(fig)
        md += [f"## {s}: top separating features", "", ", ".join(f"`{k}`" for k in top.index[:15]), ""]

    dup = df.duplicated(["lon", "lat", "season", "year"], keep=False)
    conflict = df[dup].groupby(["lon", "lat", "season", "year"]).label.nunique()
    md += ["## Label quality", "", f"Samples sharing an exact location: {int(dup.sum())}; "
           f"locations with conflicting labels: {int((conflict > 1).sum())}.", ""]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("EDA ->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
