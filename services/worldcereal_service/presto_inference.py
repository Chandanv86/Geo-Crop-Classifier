"""
Presto embedding extraction / FALLBACK handcrafted feature extractor.

(PLAN.md Part 6.3 / SAM2-adjacent WorldCereal chat, Presto math sections)

IMPLEMENTATION STATUS:
  - Real Presto: NOT available — the `presto` package from
    github.com/WorldCereal/presto-worldcereal is not pip-installable in a
    standard way, and requires specific torch versions + checkpoint files
    not publicly released in a stable format as of 2026-09.
  - FALLBACK: Handcrafted feature extractor that computes per-pixel monthly
    NDVI/NDWI/SAR statistics + phenological curve metrics, producing a
    feature vector of the same dimensionality (128) that CatBoost can train
    on. Every usage is tagged with embedding_source="handcrafted_fallback".

# FALLBACK: not real Presto embeddings — see docstring above.
# This distinction MUST survive into DagsHub run parameters.
"""
from __future__ import annotations

import os
import logging

import numpy as np

logger = logging.getLogger(__name__)

PRESTO_CHECKPOINT_PATH = os.getenv("PRESTO_CHECKPOINT_PATH", "models/presto/presto_worldcereal.pt")

# Feature dimension — matches Presto's 128-dim output so CatBoost experiments
# don't need to change their column expectations.
EMBEDDING_DIM = 128

# Which embedding source is active — logged as an MLflow param on every run.
EMBEDDING_SOURCE = "handcrafted_fallback"


def _try_load_real_presto():
    """Attempt to load the real Presto model. Returns None if unavailable."""
    try:
        # Try the WorldCereal fork first
        from presto import Presto
        if os.path.exists(PRESTO_CHECKPOINT_PATH):
            model = Presto.load_pretrained(PRESTO_CHECKPOINT_PATH)
            model.eval()
            logger.info("Real Presto model loaded successfully!")
            return model
        else:
            logger.warning(f"Presto checkpoint not found at {PRESTO_CHECKPOINT_PATH}")
            return None
    except ImportError:
        logger.info("Presto package not installed — using handcrafted fallback features")
        return None
    except Exception as e:
        logger.warning(f"Failed to load real Presto: {e} — using handcrafted fallback")
        return None


def extract_embeddings(pixel_timeseries: np.ndarray) -> np.ndarray:
    """
    Extract embeddings from pixel time series data.

    pixel_timeseries: shape (N_pixels, T=12, C) where C includes:
      - S2 bands: B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12 (indices 0-9)
      - S1 bands: VV, VH (indices 10-11)
      Total C=12 for S1+S2 only (no ERA5/DEM in this reduced pipeline).

    Returns: (N_pixels, 128) feature vectors.

    # FALLBACK: not real Presto embeddings — handcrafted spectral/temporal
    # features. See module docstring for why and what would be needed for
    # real Presto.
    """
    real_model = _try_load_real_presto()
    if real_model is not None:
        global EMBEDDING_SOURCE
        EMBEDDING_SOURCE = "presto"
        # Wire real Presto forward pass here if model loads
        # (left as placeholder since real package API is unavailable)
        raise NotImplementedError(
            "Real Presto model loaded but forward-pass wiring not implemented. "
            "This is a good sign — the package exists. Wire the actual "
            "tensor plumbing here."
        )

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
      14. Padding to reach 128 (2 features, zeros)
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
