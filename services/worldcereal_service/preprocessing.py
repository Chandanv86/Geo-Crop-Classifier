"""
Preprocessing steps from PLAN.md Part 6.3: cloud masking, monthly compositing,
normalization, and stacking into the (N_pixels, T=12, C) tensor shape that
the feature extractor (presto_inference.py) expects.

openEO's `aggregate_temporal_period(reducer="median")` (used in data_fetch.py)
already performs the monthly-median-compositing step server-side, so what
remains client-side is: reading the downloaded GeoTIFFs, aligning S1+S2 onto
a common grid, normalizing per-band, and stacking.

IMPLEMENTATION NOTE: Normalization constants below are for the HANDCRAFTED
fallback feature extractor, which works on raw reflectance/backscatter values.
If using real Presto, replace these with the exact mean/std from the Presto
checkpoint's config (they are different and checkpoint-specific).
"""
from __future__ import annotations

import os
import glob
import logging
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Sentinel-2 L2A surface reflectance is typically in [0, 10000] integer scale.
# Divide by 10000 to get [0, 1] reflectance before computing indices.
S2_SCALE_FACTOR = 10000.0

# Sentinel-1 GRD backscatter is typically in dB scale (already log-transformed
# by the CDSE processing chain). These normalization stats are approximate
# global values from WorldCereal documentation.
BAND_NORM_STATS = {
    # S2 bands (after dividing by S2_SCALE_FACTOR to get [0,1] reflectance)
    "B02": (0.1076, 0.0349),
    "B03": (0.1062, 0.0373),
    "B04": (0.0999, 0.0511),
    "B05": (0.1360, 0.0456),
    "B06": (0.2319, 0.0654),
    "B07": (0.2681, 0.0754),
    "B08": (0.2558, 0.0733),
    "B8A": (0.2880, 0.0793),
    "B11": (0.2277, 0.0862),
    "B12": (0.1468, 0.0701),
    # S1 bands (dB scale)
    "VV":  (-10.93, 4.06),
    "VH":  (-17.33, 4.65),
}

# Band ordering — must match the C dimension expected by presto_inference.py
S2_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
S1_BANDS = ["VV", "VH"]
ALL_BANDS = S2_BANDS + S1_BANDS  # C=12


def normalize_band(x: np.ndarray, band_name: str) -> np.ndarray:
    """Normalize a single band using pre-computed mean/std.

    For the handcrafted fallback feature extractor, we normalize S2 to
    [0,1] reflectance but do NOT z-score normalize — the feature extractor
    computes its own indices from reflectance values. The z-score stats
    are available here for when real Presto is used.
    """
    if band_name not in BAND_NORM_STATS:
        logger.warning(f"No normalization stats for band '{band_name}' — "
                       f"returning raw values")
        return x
    mean, std = BAND_NORM_STATS[band_name]
    return (x - mean) / max(std, 1e-10)


def read_geotiff_as_array(path: str) -> Tuple[np.ndarray, dict]:
    """Read a GeoTIFF and return (array, metadata).
    Returns array of shape (bands, H, W).
    """
    import rasterio
    with rasterio.open(path) as src:
        data = src.read()  # (bands, H, W)
        meta = {
            "crs": src.crs,
            "transform": src.transform,
            "shape": src.shape,
            "bounds": src.bounds,
            "width": src.width,
            "height": src.height,
        }
    return data, meta


def align_rasters_to_common_grid(
    s2_data: np.ndarray, s2_meta: dict,
    s1_data: np.ndarray, s1_meta: dict,
    target_res: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resample S1 and S2 rasters to a common 10m grid.

    S2 bands are natively 10m (B02/B03/B04/B08) or 20m (B05/B06/B07/B8A/B11/B12).
    S1 GRD is 10m. openEO typically delivers everything resampled to the
    requested resolution, but if grids don't align exactly, we resample here.

    For now: if shapes match, return as-is. If not, resample the smaller
    to match the larger using rasterio.warp.
    """
    if s2_data.shape[-2:] == s1_data.shape[-2:]:
        logger.info(f"S2 and S1 grids already aligned: {s2_data.shape[-2:]}")
        return s2_data, s1_data

    # Resample S1 to match S2's grid (S2 at 10m is typically the reference)
    import rasterio
    from rasterio.warp import reproject, Resampling

    target_h, target_w = s2_data.shape[-2:]
    s1_resampled = np.zeros((s1_data.shape[0], target_h, target_w), dtype=s1_data.dtype)

    for band_idx in range(s1_data.shape[0]):
        reproject(
            source=s1_data[band_idx],
            destination=s1_resampled[band_idx],
            src_transform=s1_meta["transform"],
            src_crs=s1_meta["crs"],
            dst_transform=s2_meta["transform"],
            dst_crs=s2_meta["crs"],
            resampling=Resampling.bilinear,
        )

    logger.info(f"Resampled S1 from {s1_data.shape[-2:]} to {target_h}x{target_w}")
    return s2_data, s1_resampled


def stack_to_presto_input(
    geotiff_dir: str,
    field_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Reads per-month GeoTIFFs downloaded by data_fetch.py and stacks them
    into an (N_pixels, T=12, C=12) array suitable for presto_inference.py.

    Directory structure expected:
      geotiff_dir/
        s2_month_01.tif ... s2_month_12.tif   (each with 10 S2 bands)
        s1_month_01.tif ... s1_month_12.tif   (each with 2 S1 bands)

    OR: a single multi-temporal GeoTIFF where bands are organized as
    T*C (e.g. 144 bands for 12 months × 12 channels).

    If field_mask is provided (H, W boolean), only pixels inside the mask
    are extracted (N_pixels = mask.sum()). Otherwise all pixels are used.
    """
    # Try to find monthly files
    s2_files = sorted(glob.glob(os.path.join(geotiff_dir, "s2_month_*.tif")))
    s1_files = sorted(glob.glob(os.path.join(geotiff_dir, "s1_month_*.tif")))

    if len(s2_files) >= 12 and len(s1_files) >= 12:
        return _stack_from_monthly_files(s2_files[:12], s1_files[:12], field_mask)

    # Try single multi-temporal files
    s2_file = os.path.join(geotiff_dir, "s2_composite.tif")
    s1_file = os.path.join(geotiff_dir, "s1_composite.tif")
    if os.path.exists(s2_file) and os.path.exists(s1_file):
        return _stack_from_composite_files(s2_file, s1_file, field_mask)

    # Check for any .tif files at all
    all_tifs = sorted(glob.glob(os.path.join(geotiff_dir, "*.tif")))
    if all_tifs:
        logger.warning(f"Found {len(all_tifs)} .tif files but couldn't match "
                       f"expected naming pattern. Files: {[os.path.basename(f) for f in all_tifs]}")

    raise FileNotFoundError(
        f"Could not find expected GeoTIFF files in {geotiff_dir}. "
        f"Expected either: s2_month_01..12.tif + s1_month_01..12.tif, "
        f"or s2_composite.tif + s1_composite.tif. "
        f"Run data_fetch.py first to download the imagery."
    )


def _stack_from_monthly_files(
    s2_files: list, s1_files: list,
    field_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Stack individual monthly files into (N_pixels, T=12, C=12)."""
    T = 12
    C_s2, C_s1 = len(S2_BANDS), len(S1_BANDS)

    # Read first file to get dimensions
    first_s2, first_meta = read_geotiff_as_array(s2_files[0])
    H, W = first_s2.shape[-2:]

    # Allocate (T, C, H, W) cube
    cube = np.zeros((T, C_s2 + C_s1, H, W), dtype=np.float32)

    for t in range(T):
        s2_data, s2_meta = read_geotiff_as_array(s2_files[t])
        s1_data, s1_meta = read_geotiff_as_array(s1_files[t])

        # Scale S2 to reflectance [0,1]
        s2_scaled = s2_data.astype(np.float32) / S2_SCALE_FACTOR

        # Align grids
        s2_aligned, s1_aligned = align_rasters_to_common_grid(
            s2_scaled, s2_meta, s1_data.astype(np.float32), s1_meta
        )

        cube[t, :C_s2] = s2_aligned[:C_s2]
        cube[t, C_s2:] = s1_aligned[:C_s1]

    # Reshape to (H*W, T, C) or masked (N, T, C)
    cube_hwt = cube.transpose(2, 3, 0, 1)  # (H, W, T, C)

    if field_mask is not None:
        pixels = cube_hwt[field_mask]  # (N, T, C)
    else:
        pixels = cube_hwt.reshape(-1, T, C_s2 + C_s1)

    logger.info(f"Stacked {T} months × {C_s2+C_s1} bands → {pixels.shape}")
    return pixels


def _stack_from_composite_files(
    s2_file: str, s1_file: str,
    field_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Stack composite (multi-temporal) files into (N_pixels, T=12, C=12)."""
    s2_data, s2_meta = read_geotiff_as_array(s2_file)
    s1_data, s1_meta = read_geotiff_as_array(s1_file)

    # s2_data shape: (T*C_s2, H, W) → reshape to (T, C_s2, H, W)
    C_s2, C_s1 = len(S2_BANDS), len(S1_BANDS)
    T = s2_data.shape[0] // C_s2

    if T != 12:
        logger.warning(f"Expected 12 months, got {T} from S2 composite "
                       f"({s2_data.shape[0]} bands / {C_s2} per month)")
        T = min(T, 12)

    s2_reshaped = s2_data[:T*C_s2].reshape(T, C_s2, -1, s2_data.shape[-1])
    s1_reshaped = s1_data[:T*C_s1].reshape(T, C_s1, -1, s1_data.shape[-1])

    # Scale S2
    s2_reshaped = s2_reshaped.astype(np.float32) / S2_SCALE_FACTOR
    s1_reshaped = s1_reshaped.astype(np.float32)

    H, W = s2_reshaped.shape[2], s2_reshaped.shape[3]

    cube = np.concatenate([s2_reshaped, s1_reshaped], axis=1)  # (T, C, H, W)
    cube_hwt = cube.transpose(2, 3, 0, 1)  # (H, W, T, C)

    if field_mask is not None:
        pixels = cube_hwt[field_mask]
    else:
        pixels = cube_hwt.reshape(-1, T, C_s2 + C_s1)

    logger.info(f"Stacked composite → {pixels.shape}")
    return pixels


def generate_synthetic_pixel_timeseries(
    n_pixels: int,
    crop_type: str,
    random_state: int = 42,
) -> np.ndarray:
    """
    Generate synthetic but phenologically-realistic pixel time series for
    a given crop type. Used for building the training dataset when real
    Sentinel data is not available.

    Returns: (n_pixels, T=12, C=12) array.

    The phenological patterns are based on documented crop calendars for
    India (Kharif: June-Oct rice/cotton; Rabi: Oct-Mar wheat/mustard;
    Zaid: Mar-Jun sugarcane/vegetables).

    # FALLBACK: synthetic data — see Phase 3 documentation.
    """
    rng = np.random.RandomState(random_state)
    T, C = 12, 12  # 12 months, 12 bands (10 S2 + 2 S1)
    ts = np.zeros((n_pixels, T, C), dtype=np.float32)

    # Month indices: 0=Jan, 1=Feb, ..., 11=Dec
    months = np.arange(T)

    # Crop-specific NDVI temporal profiles (reflectance-based)
    crop_profiles = {
        "wheat": {
            # Rabi crop: sown Oct-Nov, peak Feb-Mar, harvested Apr
            "ndvi_peak": (0.7, 0.12),  # (mean, std)
            "ndvi_base": (0.15, 0.05),
            "peak_months": [1, 2, 3],  # Feb, Mar, Apr
            "sow_month": 10,  # Nov (0-indexed)
            "harvest_month": 3,  # Apr
        },
        "rice": {
            # Kharif crop: transplanted Jun-Jul, peak Sep-Oct, harvested Nov
            "ndvi_peak": (0.75, 0.10),
            "ndvi_base": (0.12, 0.04),
            "peak_months": [8, 9],  # Sep, Oct
            "sow_month": 5,  # Jun
            "harvest_month": 10,  # Nov
        },
        "mustard": {
            # Rabi oilseed: sown Oct, peak Jan-Feb, harvested Mar
            "ndvi_peak": (0.65, 0.10),
            "ndvi_base": (0.13, 0.04),
            "peak_months": [0, 1],  # Jan, Feb
            "sow_month": 9,  # Oct
            "harvest_month": 2,  # Mar
        },
        "cotton": {
            # Kharif: sown May-Jun, long season, harvested Oct-Dec
            "ndvi_peak": (0.60, 0.12),
            "ndvi_base": (0.10, 0.03),
            "peak_months": [7, 8, 9],  # Aug, Sep, Oct
            "sow_month": 4,  # May
            "harvest_month": 11,  # Dec
        },
        "sugarcane": {
            # Perennial-ish: planted Feb-Mar, high NDVI most of year
            "ndvi_peak": (0.72, 0.08),
            "ndvi_base": (0.35, 0.08),
            "peak_months": [5, 6, 7, 8, 9],  # Jun-Oct
            "sow_month": 1,  # Feb
            "harvest_month": 0,  # Jan (next year)
        },
    }

    profile = crop_profiles.get(crop_type, crop_profiles["wheat"])

    for pix in range(n_pixels):
        # Generate NDVI temporal profile
        ndvi = np.full(T, profile["ndvi_base"][0] + rng.normal(0, profile["ndvi_base"][1]))
        for m in profile["peak_months"]:
            ndvi[m] = profile["ndvi_peak"][0] + rng.normal(0, profile["ndvi_peak"][1])

        # Smooth transition (simple linear interpolation from base to peak)
        for i in range(T):
            if i not in profile["peak_months"]:
                # Distance to nearest peak month
                dists = [min(abs(i - pm), T - abs(i - pm)) for pm in profile["peak_months"]]
                min_dist = min(dists)
                blend = max(0, 1 - min_dist * 0.3)
                ndvi[i] = ndvi[i] * (1 - blend) + profile["ndvi_peak"][0] * blend

        ndvi = np.clip(ndvi + rng.normal(0, 0.03, T), 0.05, 0.9)

        # Derive S2 bands from NDVI + realistic inter-band correlations
        nir = ndvi * 0.35 + 0.05 + rng.normal(0, 0.01, T)   # B08 ~ NIR
        red = nir * (1 - ndvi) / (1 + ndvi + 1e-6) + rng.normal(0, 0.005, T)  # B04
        green = red * 1.1 + 0.01 + rng.normal(0, 0.005, T)  # B03
        blue = red * 0.9 + 0.005 + rng.normal(0, 0.003, T)  # B02

        # Red edge and SWIR
        re1 = (nir + red) / 2 + rng.normal(0, 0.01, T)       # B05
        re2 = nir * 0.85 + rng.normal(0, 0.01, T)             # B06
        re3 = nir * 0.95 + rng.normal(0, 0.01, T)             # B07
        nir_narrow = nir * 1.02 + rng.normal(0, 0.01, T)      # B8A
        swir1 = (1 - ndvi) * 0.2 + 0.05 + rng.normal(0, 0.01, T)  # B11
        swir2 = swir1 * 0.7 + rng.normal(0, 0.01, T)          # B12

        # S2 bands: B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12
        ts[pix, :, 0] = np.clip(blue, 0.01, 0.5)
        ts[pix, :, 1] = np.clip(green, 0.01, 0.5)
        ts[pix, :, 2] = np.clip(red, 0.01, 0.5)
        ts[pix, :, 3] = np.clip(re1, 0.01, 0.6)
        ts[pix, :, 4] = np.clip(re2, 0.01, 0.6)
        ts[pix, :, 5] = np.clip(re3, 0.01, 0.6)
        ts[pix, :, 6] = np.clip(nir, 0.01, 0.8)
        ts[pix, :, 7] = np.clip(nir_narrow, 0.01, 0.8)
        ts[pix, :, 8] = np.clip(swir1, 0.01, 0.5)
        ts[pix, :, 9] = np.clip(swir2, 0.01, 0.5)

        # S1 SAR backscatter (dB scale)
        # Vegetation backscatter increases with biomass (VV: -8 to -14 dB, VH: -14 to -22 dB)
        vv_base = -12.0 + rng.normal(0, 1.5)
        vh_base = -19.0 + rng.normal(0, 1.5)
        vv_variation = ndvi * 3.0  # more vegetation = slightly higher backscatter
        vh_variation = ndvi * 4.0

        ts[pix, :, 10] = vv_base + vv_variation + rng.normal(0, 0.5, T)
        ts[pix, :, 11] = vh_base + vh_variation + rng.normal(0, 0.5, T)

    return ts
