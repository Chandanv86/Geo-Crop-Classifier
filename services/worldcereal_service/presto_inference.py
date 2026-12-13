"""
Monthly time series -> 128-dim Presto embeddings.

Used by scripts/training/presto_embed.py to test the WorldCereal recipe (Presto embeddings -> CatBoost)
against our engineered features and the TempCNN on the same real labels and folds. Not used for serving.

Two backends, selected with the EMBEDDING_BACKEND env var:

  "presto"      Real Presto encoder (Tseng et al. 2023, NASA Harvest, MIT licence),
                vendored in ./presto_vendor with the official pretrained checkpoint
                (models/presto/presto_default.pt; fetch it with
                scripts/download_presto_weights.py). Runs on CPU.
  "handcrafted" Deterministic spectral/temporal features with the same 128-dim
                shape (the earlier stand-in; kept so old experiments reproduce).
  "auto"        (default) Presto if torch + checkpoint are available, otherwise
                handcrafted, with a warning.

The active backend is exposed as EMBEDDING_SOURCE ("presto" or
"handcrafted_fallback") and should be logged with every prediction/run.

Input contract, shape (N_samples, T months, 12):
  channels 0-9  : Sentinel-2 L2A B02,B03,B04,B05,B06,B07,B08,B8A,B11,B12 as
                  surface reflectance in [0, 1]
  channels 10-11: Sentinel-1 VV, VH backscatter in dB
  NaN marks a missing observation (cloud, no acquisition); Presto masks those
  tokens instead of seeing fake zeros.

Note: this is the *pretrained* Presto (self-supervised on global data), not the
WorldCereal-fine-tuned variant. Its embeddings are general-purpose; the crop
knowledge comes from the classifier trained on top of them.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PRESTO_CHECKPOINT_PATH = os.getenv(
    "PRESTO_WEIGHTS_PATH",
    os.path.join(_PROJECT_ROOT, "models", "presto", "presto_default.pt"),
)
if not os.path.isabs(PRESTO_CHECKPOINT_PATH):
    PRESTO_CHECKPOINT_PATH = os.path.join(_PROJECT_ROOT, PRESTO_CHECKPOINT_PATH)

EMBEDDING_DIM = 128

# Which embedding source produced the most recent output; log this with results.
EMBEDDING_SOURCE = "handcrafted_fallback"

# ---------------------------------------------------------------------------
# Presto input layout and normalisation (copied from the official
# presto/dataops/pipelines/s1_s2_era5_srtm.py so inputs match pre-training).
# ---------------------------------------------------------------------------
PRESTO_BANDS = [
    "VV", "VH",
    "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12",
    "temperature_2m", "total_precipitation",
    "elevation", "slope",
    "NDVI",
]
_S1 = slice(0, 2)
_S2 = slice(2, 12)
_ERA5 = slice(12, 14)
_SRTM = slice(14, 16)
_NDVI = 16
_B4, _B8 = 4, 8  # positions of B4 / B8 inside PRESTO_BANDS

# Presto groups; mirrors presto_vendor.BANDS_GROUPS_IDX (kept local so the
# token-count helper works without importing torch).
_GROUPS = {
    "S1": [0, 1], "S2_RGB": [2, 3, 4], "S2_Red_Edge": [5, 6, 7],
    "S2_NIR_10m": [8], "S2_NIR_20m": [9], "S2_SWIR": [10, 11],
    "ERA5": [12, 13], "SRTM": [14, 15], "NDVI": [16],
}
NUM_DW_CLASSES = 9  # Dynamic World value 9 == "missing" -> token masked

_presto_encoder = None
_presto_load_error: Optional[str] = None


def _load_presto_encoder():
    """Load the vendored Presto encoder once. Returns None if unavailable."""
    global _presto_encoder, _presto_load_error
    if _presto_encoder is not None or _presto_load_error is not None:
        return _presto_encoder
    try:
        import torch
        from presto_vendor import Presto
    except ImportError as e:
        _presto_load_error = f"torch/presto_vendor not importable: {e}"
        return None
    if not os.path.exists(PRESTO_CHECKPOINT_PATH):
        _presto_load_error = (
            f"Presto checkpoint missing at {PRESTO_CHECKPOINT_PATH}; "
            "run scripts/download_presto_weights.py"
        )
        return None
    model = Presto.construct()
    state = torch.load(PRESTO_CHECKPOINT_PATH, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    _presto_encoder = model.encoder
    logger.info("Loaded Presto encoder from %s", PRESTO_CHECKPOINT_PATH)
    return _presto_encoder


def resolve_backend(backend: Optional[str] = None) -> str:
    """Return "presto" or "handcrafted" for the requested/configured backend."""
    backend = (backend or os.getenv("EMBEDDING_BACKEND", "auto")).lower()
    if backend == "handcrafted":
        return "handcrafted"
    encoder = _load_presto_encoder()
    if encoder is not None:
        return "presto"
    if backend == "presto":
        raise RuntimeError(f"EMBEDDING_BACKEND=presto but Presto is unavailable: {_presto_load_error}")
    logger.warning("Presto unavailable (%s); using handcrafted fallback features", _presto_load_error)
    return "handcrafted"


def to_presto_input(
    pixel_timeseries: np.ndarray,
    era5: Optional[np.ndarray] = None,
    srtm: Optional[np.ndarray] = None,
):
    """
    Convert the (N, T, 12) service tensor into Presto's normalised (N, T, 17)
    input plus a mask of the same shape (1 = missing / masked).

    era5: optional (N, T, 2) [temperature_2m in K, total_precipitation in m]
    srtm: optional (N, 2) [elevation m, slope degrees]
    Absent auxiliary inputs are masked, which Presto was pre-trained to handle.
    """
    ts = np.asarray(pixel_timeseries, dtype=np.float32)
    if ts.ndim != 3 or ts.shape[2] != 12:
        raise ValueError(f"Expected (N, T, 12) S2+S1 tensor, got {ts.shape}")
    N, T, _ = ts.shape
    x = np.zeros((N, T, len(PRESTO_BANDS)), dtype=np.float32)
    missing = np.ones_like(x, dtype=bool)

    s2 = ts[:, :, :10]
    s1 = ts[:, :, 10:12]

    # S1: Presto normalises dB as (x + 25) / 25.
    x[:, :, _S1] = (s1 + 25.0) / 25.0
    missing[:, :, _S1] = np.isnan(s1)

    # S2: Presto divides L2A digital numbers by 1e4 == reflectance in [0, 1].
    # A time step's optical bands are kept or dropped together.
    s2_missing = np.isnan(s2).any(axis=2, keepdims=True)
    x[:, :, _S2] = s2
    missing[:, :, _S2] = np.broadcast_to(s2_missing, (N, T, 10))

    if era5 is not None:
        era5 = np.asarray(era5, dtype=np.float32)
        x[:, :, 12] = (era5[:, :, 0] - 272.15) / 35.0
        x[:, :, 13] = era5[:, :, 1] / 0.03
        missing[:, :, _ERA5] = np.isnan(era5)
    if srtm is not None:
        srtm = np.asarray(srtm, dtype=np.float32)
        x[:, :, 14] = (srtm[:, 0] / 2000.0)[:, None]
        x[:, :, 15] = (srtm[:, 1] / 50.0)[:, None]
        missing[:, :, _SRTM] = np.isnan(srtm)[:, None, :]

    b4, b8 = x[:, :, _B4], x[:, :, _B8]
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = np.where((b8 + b4) > 0, (b8 - b4) / (b8 + b4), 0.0)
    x[:, :, _NDVI] = ndvi
    missing[:, :, _NDVI] = s2_missing[:, :, 0]

    x = np.where(missing, 0.0, x).astype(np.float32)
    return x, missing.astype(np.float32)


def _masked_token_counts(mask: np.ndarray) -> np.ndarray:
    """Number of masked EO tokens per pixel, using Presto's grouping rules."""
    count = np.zeros(mask.shape[0], dtype=np.int64)
    for name, idx in _GROUPS.items():
        group = mask[:, :, idx].max(axis=2)  # (N, T)
        if name == "SRTM":
            group = group[:, :1]  # static: one token
        count += group.sum(axis=1).astype(np.int64)
    return count


def valid_observation_counts(pixel_timeseries: np.ndarray) -> dict:
    """How many months have optical / radar data, per pixel."""
    ts = np.asarray(pixel_timeseries)
    return {
        "s2_months": (~np.isnan(ts[:, :, :10]).any(axis=2)).sum(axis=1),
        "s1_months": (~np.isnan(ts[:, :, 10:12]).any(axis=2)).sum(axis=1),
    }


def _extract_presto(pixel_timeseries, latlons, start_month, era5, srtm, batch_size=2048):
    import torch

    encoder = _load_presto_encoder()
    x, mask = to_presto_input(pixel_timeseries, era5=era5, srtm=srtm)
    N, T, _ = x.shape
    if T > encoder.max_sequence_length:
        raise ValueError(f"Presto supports at most {encoder.max_sequence_length} time steps, got {T}")

    latlons = np.asarray(latlons, dtype=np.float32)
    if latlons.ndim == 1:
        latlons = np.broadcast_to(latlons, (N, 2))
    if latlons.shape != (N, 2):
        raise ValueError(f"latlons must be (2,) or (N, 2) [lat, lon], got {latlons.shape}")

    dw = np.full((N, T), NUM_DW_CLASSES, dtype=np.int64)  # Dynamic World not used -> masked
    out = np.zeros((N, EMBEDDING_DIM), dtype=np.float32)

    # Presto drops masked tokens by reshaping, so every item in a batch must
    # have the same number of masked tokens. Batch pixels by that count.
    counts = _masked_token_counts(mask)
    with torch.no_grad():
        for c in np.unique(counts):
            idx = np.flatnonzero(counts == c)
            for s in range(0, len(idx), batch_size):
                b = idx[s:s + batch_size]
                emb = encoder(
                    torch.from_numpy(x[b]),
                    dynamic_world=torch.from_numpy(dw[b]),
                    latlons=torch.from_numpy(np.ascontiguousarray(latlons[b])),
                    mask=torch.from_numpy(mask[b]),
                    month=int(start_month),
                    eval_task=True,
                )
                out[b] = emb.cpu().numpy()
    return out


def extract_embeddings(
    pixel_timeseries: np.ndarray,
    latlons: Optional[np.ndarray] = None,
    start_month: int = 0,
    era5: Optional[np.ndarray] = None,
    srtm: Optional[np.ndarray] = None,
    backend: Optional[str] = None,
) -> np.ndarray:
    """
    pixel_timeseries: (N, T, 12) per the module contract (NaN = missing).
    latlons: (2,) or (N, 2) [lat, lon] in degrees. Required for Presto.
    start_month: 0-based calendar month of time step 0 (0 = January).

    Returns (N, 128) float32. Sets EMBEDDING_SOURCE.
    """
    global EMBEDDING_SOURCE
    chosen = resolve_backend(backend)
    if chosen == "presto":
        if latlons is None:
            raise ValueError("Presto needs latlons ([lat, lon] per pixel or one pair for all)")
        if not 0 <= int(start_month) < 12:
            raise ValueError("start_month must be in 0..11")
        EMBEDDING_SOURCE = "presto"
        return _extract_presto(pixel_timeseries, latlons, start_month, era5, srtm)

    EMBEDDING_SOURCE = "handcrafted_fallback"
    return _extract_handcrafted_features(pixel_timeseries)


def _extract_handcrafted_features(pixel_timeseries: np.ndarray) -> np.ndarray:
    """
    # FALLBACK: not real Presto embeddings.

    Computes handcrafted spectral/temporal features that are directionally
    meaningful for crop classification — these capture the same phenological
    signals that Presto learns, just less optimally.

    Feature groups (128 total):
      1. Monthly NDVI values (12 features)
      2. Monthly NDWI values (12 features)
      3. Monthly NDVI-Red-Edge (12 features) 
      4. Monthly EVI-like index (12 features)
      5. NDVI statistics: mean, std, min, max, range, skew, kurtosis, 
         peak_month, trough_month, greenup_rate, senescence_rate (11 features)
      6. NDWI statistics: same 11 stats (11 features)
      7. SAR VV monthly values (12 features)
      8. SAR VH monthly values (12 features)
      9. SAR VV/VH ratio monthly (12 features)
      10. SAR statistics: VV_mean, VV_std, VH_mean, VH_std, ratio_mean,
          ratio_std (6 features)
      11. Cross-sensor: NDVI-VV correlation, NDVI-VH correlation (2 features)
      12. Band ratios and indices: SWIR/NIR mean, Red/Green mean (2 features)
      13. Temporal autocorrelation lag-1 for NDVI and VV (2 features)
      14. Padding to reach 128 (columns 118-127, 10 features, always zero)
    """
    N, T, C = pixel_timeseries.shape
    features = np.zeros((N, EMBEDDING_DIM), dtype=np.float32)

    # Guard against NaN/inf
    ts = np.nan_to_num(pixel_timeseries, nan=0.0, posinf=1e4, neginf=-1e4)

    # Extract individual bands (C=12: 10 S2 bands + 2 S1 bands)
    # S2: B02(0), B03(1), B04(2), B05(3), B06(4), B07(5), B08(6), B8A(7), B11(8), B12(9)
    # S1: VV(10), VH(11)
    has_s2 = C >= 10
    has_s1 = C >= 12

    idx = 0

    if has_s2:
        red = ts[:, :, 2]    # B04
        green = ts[:, :, 1]  # B03
        blue = ts[:, :, 0]   # B02
        nir = ts[:, :, 6]    # B08
        re1 = ts[:, :, 3]    # B05 (Red Edge 1)
        swir1 = ts[:, :, 8]  # B11

        # 1. Monthly NDVI (12)
        ndvi = _safe_ratio(nir - red, nir + red)
        features[:, idx:idx+T] = ndvi
        idx += T  # 12

        # 2. Monthly NDWI (12)
        ndwi = _safe_ratio(green - nir, green + nir)
        features[:, idx:idx+T] = ndwi
        idx += T  # 24

        # 3. Monthly NDVI-RedEdge (12)
        ndvi_re = _safe_ratio(nir - re1, nir + re1)
        features[:, idx:idx+T] = ndvi_re
        idx += T  # 36

        # 4. Monthly EVI-like index (12)
        evi = _safe_ratio(2.5 * (nir - red), nir + 6*red - 7.5*blue + 1)
        features[:, idx:idx+T] = evi
        idx += T  # 48

        # 5. NDVI statistics (11)
        features[:, idx:idx+11] = _compute_timeseries_stats(ndvi)
        idx += 11  # 59

        # 6. NDWI statistics (11)
        features[:, idx:idx+11] = _compute_timeseries_stats(ndwi)
        idx += 11  # 70
    else:
        idx = 70  # skip S2 features, leave as zeros

    if has_s1:
        vv = ts[:, :, 10]
        vh = ts[:, :, 11]
        vv_vh_ratio = _safe_ratio(vv, vh)

        # 7. SAR VV monthly (12)
        features[:, idx:idx+T] = vv
        idx += T  # 82

        # 8. SAR VH monthly (12)
        features[:, idx:idx+T] = vh
        idx += T  # 94

        # 9. SAR VV/VH ratio monthly (12)
        features[:, idx:idx+T] = vv_vh_ratio
        idx += T  # 106

        # 10. SAR statistics (6)
        features[:, idx] = np.mean(vv, axis=1)
        features[:, idx+1] = np.std(vv, axis=1)
        features[:, idx+2] = np.mean(vh, axis=1)
        features[:, idx+3] = np.std(vh, axis=1)
        features[:, idx+4] = np.mean(vv_vh_ratio, axis=1)
        features[:, idx+5] = np.std(vv_vh_ratio, axis=1)
        idx += 6  # 112

        # 11. Cross-sensor correlations (2) — only if both S1+S2 present
        if has_s2:
            for pix in range(N):
                features[pix, idx] = _safe_corr(ndvi[pix], vv[pix])
                features[pix, idx+1] = _safe_corr(ndvi[pix], vh[pix])
        idx += 2  # 114
    else:
        idx = 114

    if has_s2:
        # 12. Band ratios (2)
        swir_nir = _safe_ratio(np.mean(ts[:, :, 8], axis=1), np.mean(ts[:, :, 6], axis=1))
        red_green = _safe_ratio(np.mean(ts[:, :, 2], axis=1), np.mean(ts[:, :, 1], axis=1))
        features[:, idx] = swir_nir
        features[:, idx+1] = red_green
        idx += 2  # 116

        # 13. Temporal autocorrelation (2)
        features[:, idx] = _temporal_autocorr(ndvi)
        idx += 1  # 117
    else:
        idx = 117

    if has_s1:
        features[:, idx] = _temporal_autocorr(ts[:, :, 10])
        idx += 1  # 118
    else:
        idx = 118

    # Remaining features (idx through 127) left as zeros — padding to 128

    # Replace any NaN/inf that crept in
    features = np.nan_to_num(features, nan=0.0, posinf=1e4, neginf=-1e4)

    return features


def _safe_ratio(numerator, denominator):
    """Element-wise ratio with zero-division protection."""
    denom = np.where(np.abs(denominator) < 1e-10, 1e-10, denominator)
    return np.clip(numerator / denom, -3.0, 3.0)


def _safe_corr(x, y):
    """Pearson correlation with zero-variance protection."""
    if np.std(x) < 1e-10 or np.std(y) < 1e-10:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _temporal_autocorr(ts):
    """Lag-1 autocorrelation per pixel. ts shape: (N, T)."""
    N, T = ts.shape
    result = np.zeros(N)
    for i in range(N):
        if np.std(ts[i]) < 1e-10:
            result[i] = 0.0
        else:
            result[i] = np.corrcoef(ts[i, :-1], ts[i, 1:])[0, 1]
    return np.nan_to_num(result)


def _compute_timeseries_stats(ts):
    """
    Compute 11 statistical features from a (N, T) time series:
    mean, std, min, max, range, skewness, kurtosis,
    peak_month, trough_month, greenup_rate, senescence_rate
    """
    N, T = ts.shape
    stats = np.zeros((N, 11), dtype=np.float32)

    stats[:, 0] = np.mean(ts, axis=1)
    stats[:, 1] = np.std(ts, axis=1)
    stats[:, 2] = np.min(ts, axis=1)
    stats[:, 3] = np.max(ts, axis=1)
    stats[:, 4] = stats[:, 3] - stats[:, 2]  # range

    # Skewness
    mean = stats[:, 0:1]
    std = np.maximum(stats[:, 1:2], 1e-10)
    centered = ts - mean
    stats[:, 5] = np.mean((centered / std) ** 3, axis=1)

    # Kurtosis
    stats[:, 6] = np.mean((centered / std) ** 4, axis=1) - 3.0

    # Peak and trough month (0-indexed)
    stats[:, 7] = np.argmax(ts, axis=1).astype(np.float32)
    stats[:, 8] = np.argmin(ts, axis=1).astype(np.float32)

    # Greenup rate: max increase between consecutive months
    diffs = np.diff(ts, axis=1)
    stats[:, 9] = np.max(diffs, axis=1)

    # Senescence rate: max decrease between consecutive months
    stats[:, 10] = np.min(diffs, axis=1)

    return np.nan_to_num(stats)
