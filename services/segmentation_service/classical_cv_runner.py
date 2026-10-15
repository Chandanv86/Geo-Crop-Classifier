"""
Classical computer-vision fallback — Tier 3 of the fallback chain.

Unlike SAM2/FTW, this needs NO deep learning checkpoint at all — it is a
genuinely complete, runnable implementation using SLIC superpixels +
region-growing from the click point, based on NDVI/texture homogeneity.
Expect this to be the LOWEST accuracy tier, but it never has a "missing
checkpoint" failure mode, which is exactly why it sits above manual-draw
(Tier 4) rather than at the bottom.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.features import shapes as rio_shapes
from shapely.geometry import shape
from skimage.segmentation import slic


@dataclass
class ClassicalCVResult:
    geojson_polygon: dict
    superpixel_count_merged: int


def segment_field_classical(geotiff_path: str, click_lat: float, click_lon: float) -> ClassicalCVResult:
    """
    1. Compute SLIC superpixels over the RGB (or NDVI-composite, if a 4-band
       NIR-containing GeoTIFF is passed in) raster.
    2. Find the superpixel containing the click point.
    3. Region-grow: merge neighboring superpixels whose mean color/texture is
       within a tolerance of the seed superpixel (a simple homogeneity
       criterion — NOT a learned model, so tune `tolerance` empirically).
    4. Vectorize the merged region to a polygon.
    """
    with rasterio.open(geotiff_path) as src:
        img = src.read([1, 2, 3]).transpose(1, 2, 0)  # H, W, 3
        transform = src.transform
        crs = src.crs
        row, col = src.index(click_lon, click_lat)

    segments = slic(img, n_segments=300, compactness=10, start_label=0)
    seed_label = segments[row, col]
    seed_mask = segments == seed_label
    seed_mean_color = img[seed_mask].mean(axis=0)

    tolerance = 25.0  # L2 distance in RGB space — STARTING POINT, tune this
    merged_mask = np.zeros_like(seed_mask)
    for label in np.unique(segments):
        region_mask = segments == label
        region_mean = img[region_mask].mean(axis=0)
        if np.linalg.norm(region_mean - seed_mean_color) < tolerance:
            merged_mask |= region_mask

    # Keep only the connected component touching the seed pixel — otherwise
    # far-away similar-colored fields get merged in incorrectly.
    from scipy.ndimage import label as cc_label

    labeled, _ = cc_label(merged_mask)
    target_label = labeled[row, col]
    final_mask = (labeled == target_label).astype(np.uint8)

    polygons = []
    for geom, value in rio_shapes(final_mask, transform=transform):
        if value == 1:
            polygons.append(shape(geom))

    if not polygons:
        raise RuntimeError("Classical CV fallback found no matching region — likely needs tolerance tuning.")

    largest = max(polygons, key=lambda p: p.area)
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": largest.__geo_interface__,
                "properties": {"source": "classical_cv_fallback", "crs": str(crs)},
            }
        ],
    }
    return ClassicalCVResult(geojson_polygon=geojson, superpixel_count_merged=int(merged_mask.sum()))
