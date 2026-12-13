"""
Feature engineering: time series -> one row per sample (for CatBoost) + a tensor (for deep models).

Usage:
  python scripts/training/features.py [--long A.parquet B.parquet ...] [--labels L.parquet]
                                      [--meteo M.parquet] [--out DIR] [--min-s2-obs 4]

Writes to --out (default external_data/training):
  features.parquet  sample_id, label, season, source, year, lon, lat, block + all features
  cube.npz          x (N,T,C) gap-filled channels incl. weather, obs (N,T,C) real-observation mask,
                    channels, sample_id   -> used by train_temporal.py

Feature groups (prefix -> meaning):
  <CH>_tNN          smoothed value of channel CH at dekad NN of the season window (all S2 bands,
                    indices, VV/VH dB, ratio, RVI)
  <CH>_mean/std/min/max/p10/p90/tmax/tmin   whole-season statistics
  ph_*              NDVI phenology: base, peak, amplitude, green-up / peak / senescence dekad,
                    season length, integral, steepest rise and fall
  pk_*              values at -9..+9 dekads from each field's own NDVI peak (sowing-date invariant)
  sar_*             radar: VH minimum and when (rice flooding dip), VH rise after the dip, VH range
  met_*             weather (Open-Meteo / ERA5): GDD over the window, GDD at green-up and at peak,
                    GDD from green-up to peak, rain totals, hot days
  dem, n_s2_obs     elevation, number of cloud-free optical dekads
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DEFAULT_LABELS, DEFAULT_LONG, DEFAULT_METEO, DEFAULT_WORK, N_DEKADS, TS_CHANNELS,  # noqa: E402
                    dekad_number, prepare, smooth)

T_BASE = {"rabi": 5.0, "kharif": 10.0}     # deg C; wheat/mustard ~0-5, rice/maize/cotton ~10
HOT_DAY_C = 35.0


def cell_of(x, y, deg=0.1):            # same rule as scripts/datasets/fetch_meteo_openmeteo.py
    return f"{int(np.floor(x / deg))}_{int(np.floor(y / deg))}"


def meteo_dekads(meta: pd.DataFrame, labels: gpd.GeoDataFrame, meteo_path: Path):
    """Per sample, per dekad: GDD sum, rain sum, hot-day count. NaN where weather is missing."""
    n = len(meta)
    out = np.full((n, N_DEKADS, 3), np.nan, dtype=np.float32)
    if not Path(meteo_path).exists():
        print("! no weather file, met_* features will be NaN:", meteo_path)
        return out
    lab = labels.set_index("sample_id").loc[meta.sample_id]
    pt = lab.geometry.representative_point()
    key = pd.DataFrame({"cell": [cell_of(x, y) for x, y in zip(pt.x, pt.y)],
                        "window_start": lab.window_start.astype(str).values, "season": meta.season.values})
    m = pd.read_parquet(meteo_path)
    m["window_start"] = m.window_start.astype(str)
    m["t"] = (dekad_number(m.date) - dekad_number(pd.to_datetime(m.window_start))).astype(int)
    m = m[(m.t >= 0) & (m.t < N_DEKADS)]
    # GDD depends on the season's base temperature; compute both and pick per sample
    for s, tb in T_BASE.items():
        m[f"gdd_{s}"] = np.maximum(0.0, (m.tmax + m.tmin) / 2 - tb)
    m["hot"] = (m.tmax > HOT_DAY_C).astype(float)
    agg = m.groupby(["cell", "window_start", "t"])[["gdd_rabi", "gdd_kharif", "precip_mm", "hot"]].sum()
    agg = agg.reset_index()
    key["row"] = np.arange(n)
    j = key.merge(agg, on=["cell", "window_start"], how="inner")
    gdd = np.where(j.season == "rabi", j.gdd_rabi, j.gdd_kharif)
    out[j.row.to_numpy(), j.t.to_numpy(), 0] = gdd
    out[j.row.to_numpy(), j.t.to_numpy(), 1] = j.precip_mm.to_numpy()
    out[j.row.to_numpy(), j.t.to_numpy(), 2] = j.hot.to_numpy()
    print(f"weather found for {np.isfinite(out[:, 0, 0]).mean():.0%} of samples")
    return out


def phenology(ndvi: np.ndarray) -> pd.DataFrame:
    """ndvi: (N,T) smoothed, gap-filled. Threshold method at 50 % of the seasonal amplitude."""
    n, T = ndvi.shape
    t = np.arange(T)
    base = np.percentile(ndvi, 10, axis=1)
    peak = ndvi.max(1)
    tpk = ndvi.argmax(1)
    amp = peak - base
    thr = base + 0.5 * amp
    above = ndvi >= thr[:, None]
    before = above & (t[None, :] <= tpk[:, None])
    after = above & (t[None, :] >= tpk[:, None])
    # green-up = start of the contiguous run of 'above' that ends at the peak
    sos = np.array([tpk[i] - np.argmin(before[i, :tpk[i] + 1][::-1]) + 1 if not before[i, :tpk[i] + 1].all() else 0
                    for i in range(n)])
    eos = np.array([tpk[i] + np.argmin(after[i, tpk[i]:]) - 1 if not after[i, tpk[i]:].all() else T - 1
                    for i in range(n)])
    d = np.diff(ndvi, axis=1)
    return pd.DataFrame({
        "ph_base": base, "ph_peak": peak, "ph_amp": amp, "ph_t_peak": tpk,
        "ph_t_sos": sos, "ph_t_eos": eos, "ph_len": eos - sos + 1,
        "ph_integral": np.clip(ndvi - base[:, None], 0, None).sum(1),
        "ph_rise_max": d.max(1), "ph_fall_max": -d.min(1),
        "ph_t_rise": d.argmax(1), "ph_t_fall": d.argmin(1),
        # second peak -> double cropping / intercrop signal
        "ph_n_peaks": ((ndvi[:, 1:-1] > ndvi[:, :-2]) & (ndvi[:, 1:-1] >= ndvi[:, 2:])
                       & (ndvi[:, 1:-1] > thr[:, None])).sum(1),
    })


def sar_features(vh_db: np.ndarray, vhvv: np.ndarray) -> pd.DataFrame:
    tmin = vh_db.argmin(1)
    vmin = vh_db.min(1)
    after_max = np.array([vh_db[i, tmin[i]:].max() for i in range(len(vh_db))])
    return pd.DataFrame({
        "sar_vh_min": vmin, "sar_t_vh_min": tmin,
        "sar_vh_rise_after_min": after_max - vmin,      # rice: flooded (low) then canopy (high)
        "sar_vh_range": vh_db.max(1) - vmin,
        "sar_vhvv_mean": vhvv.mean(1), "sar_vhvv_max": vhvv.max(1),
    })


PEAK_CHANNELS = ["NDVI", "NDRE", "LSWI", "EVI", "NBR", "VH_dB", "VHVV_dB"]
PEAK_OFFSETS = [-9, -6, -3, 0, 3, 6, 9]            # dekads relative to the NDVI peak (+-3 months)


def peak_aligned(sm: np.ndarray, C: dict, tpk: np.ndarray) -> pd.DataFrame:
    """Values at fixed offsets from each field's OWN NDVI peak.
    The calendar features (<CH>_tNN) assume everybody sows on the same date. A Punjab wheat field sown in
    mid-November and a Bihar field sown in mid-December have the same curve shifted by ~3 dekads; aligned on
    the peak they look identical. This makes the shape of the season comparable across regions."""
    n, T, _ = sm.shape
    rows = np.arange(n)
    cols = {}
    for ch in PEAK_CHANNELS:
        v = sm[:, :, C[ch]]
        for o in PEAK_OFFSETS:
            t = np.clip(tpk + o, 0, T - 1)
            name = f"pk_{ch}_{'m' if o < 0 else 'p'}{abs(o)}"
            cols[name] = v[rows, t]
    f = pd.DataFrame(cols)
    # shape descriptors: how fast the crop greens up into the peak and dries down after it
    f["pk_NDVI_rise3"] = f.pk_NDVI_p0 - f.pk_NDVI_m3
    f["pk_NDVI_fall3"] = f.pk_NDVI_p0 - f.pk_NDVI_p3
    f["pk_LSWI_minus_NDVI"] = f.pk_LSWI_p0 - f.pk_NDVI_p0
    return f


def met_features(met: np.ndarray, ph: pd.DataFrame) -> pd.DataFrame:
    gdd, rain, hot = met[:, :, 0], met[:, :, 1], met[:, :, 2]
    cum = np.nancumsum(gdd, axis=1)
    idx = np.arange(len(met))
    sos, pk = ph.ph_t_sos.to_numpy(), ph.ph_t_peak.to_numpy()
    f = pd.DataFrame({
        "met_gdd_total": np.nansum(gdd, 1),
        "met_gdd_at_sos": cum[idx, sos],
        "met_gdd_at_peak": cum[idx, pk],
        "met_gdd_sos_to_peak": cum[idx, pk] - cum[idx, sos],
        "met_rain_total": np.nansum(rain, 1),
        "met_rain_first9": np.nansum(rain[:, :9], 1),     # sowing period
        "met_hot_days": np.nansum(hot, 1),
    })
    f[~np.isfinite(gdd[:, 0])] = np.nan                    # no weather -> NaN, CatBoost handles it
    return f


def build(long_paths, labels_path, meteo_path, out_dir: Path, min_s2_obs: int):
    cube, obs, meta, dropped = prepare(long_paths, min_s2_obs)
    print(f"{len(meta)} samples after preprocessing ({dropped} dropped: < {min_s2_obs} cloud-free dekads)")
    labels = gpd.read_parquet(labels_path)
    sm = smooth(cube, 3)
    C = {ch: i for i, ch in enumerate(TS_CHANNELS)}

    cols = {}
    for ch, j in C.items():
        v = sm[:, :, j]
        for t in range(N_DEKADS):
            cols[f"{ch}_t{t:02d}"] = v[:, t]
        cols[f"{ch}_mean"], cols[f"{ch}_std"] = v.mean(1), v.std(1)
        cols[f"{ch}_min"], cols[f"{ch}_max"] = v.min(1), v.max(1)
        cols[f"{ch}_p10"], cols[f"{ch}_p90"] = np.percentile(v, 10, 1), np.percentile(v, 90, 1)
        cols[f"{ch}_tmax"], cols[f"{ch}_tmin"] = v.argmax(1), v.argmin(1)
    feats = pd.DataFrame(cols)
    ph = phenology(sm[:, :, C["NDVI"]])
    pk = peak_aligned(sm, C, ph.ph_t_peak.to_numpy())
    sar = sar_features(sm[:, :, C["VH_dB"]], sm[:, :, C["VHVV_dB"]])
    met = meteo_dekads(meta, labels, meteo_path)
    mf = met_features(met, ph)

    lab = labels.set_index("sample_id").loc[meta.sample_id]
    pt = lab.geometry.representative_point()
    info = meta[["sample_id", "label", "season", "source", "year"]].copy()
    info["lon"], info["lat"] = pt.x.values, pt.y.values
    info["block"] = (np.floor(info.lon).astype(int).astype(str) + "_" + np.floor(info.lat).astype(int).astype(str))
    info["dem"], info["n_s2_obs"] = meta.DEM.values, meta.n_s2_obs.values
    table = pd.concat([info, feats, ph, pk, sar, mf], axis=1)

    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_dir / "features.parquet")
    x = np.concatenate([cube, np.nan_to_num(met, nan=0.0)], axis=2).astype(np.float32)
    o = np.concatenate([obs, np.repeat(np.isfinite(met[:, :, :1]), 3, axis=2)], axis=2)
    np.savez_compressed(out_dir / "cube.npz", x=x, obs=o, channels=np.array(TS_CHANNELS + ["GDD", "RAIN", "HOT"]),
                        sample_id=meta.sample_id.to_numpy(dtype=str))
    print(f"features: {table.shape[1] - 9} columns -> {out_dir / 'features.parquet'}")
    print(f"tensor  : {x.shape} -> {out_dir / 'cube.npz'}")
    return table


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", nargs="+", default=[str(p) for p in DEFAULT_LONG])
    ap.add_argument("--labels", default=str(DEFAULT_LABELS))
    ap.add_argument("--meteo", default=str(DEFAULT_METEO))
    ap.add_argument("--out", default=str(DEFAULT_WORK))
    ap.add_argument("--min-s2-obs", type=int, default=4)
    a = ap.parse_args()
    build(a.long, a.labels, Path(a.meteo), Path(a.out), a.min_s2_obs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
