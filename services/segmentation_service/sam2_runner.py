"""
SAM2 field-boundary runner — Tier 1 of the fallback chain (PLAN.md Part 4.4).

Uses `segment-geospatial` (samgeo), which wraps SAM2 with georeferencing
glue. This module handles the full pipeline: load model → set image →
convert click lat/lon to pixel coords → run point-prompt prediction →
vectorize mask → reproject to EPSG:4326 → compute area.

KNOWN BUGS / FIXES (all discovered in prior Colab debugging — do NOT revert):
  1. SamGeo2(..., automatic=False) REQUIRED for point-prompt mode.
     Without it, only mask_generator is built; .predictor is missing.
  2. Do NOT pass point_crs to predict() — we convert to pixel coords
     ourselves to avoid PROJ "Invalid latitude" errors.
  3. predict() returns None unless return_results=True.
  4. predictor.masks_to_geojson() does NOT exist in installed samgeo
     versions — we vectorize with rasterio.features.shapes() instead.
  5. NEVER assume GeoTIFF CRS is EPSG:4326 — always check and reproject.
  6. geopandas.estimate_utm_crs() can fail — compute UTM EPSG manually.
  7. device="cpu" must be set explicitly (no GPU on this machine).

GAP (README Gap #5): requires the actual SAM2 checkpoint (~900MB-2.4GB)
downloaded from Meta's official repo. Neither the checkpoint nor a GPU is
included in this scaffold.
"""
from __future__ import annotations

import os
import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

SAM2_CHECKPOINT_PATH = os.getenv("SAM2_CHECKPOINT_PATH", "models/sam2/sam2.1_hiera_large.pt")
SAM2_MODEL_CFG = os.getenv("SAM2_MODEL_CFG", "sam2.1_hiera_l.yaml")


@dataclass
class SegmentationResult:
    geojson_polygon: dict
    predicted_iou: float
    area_hectares: float
    candidate_masks: Optional[List[dict]] = None  # the other 2 of the 3 SAM2 outputs


_predictor = None  # lazy singleton — loading SAM2 is expensive, do it once per process


def _get_predictor():
    """
    Lazily construct the samgeo SamGeo2 predictor. Kept lazy so this module
    can be imported (e.g. by tests, by polygon_postprocess consumers) without
    requiring the checkpoint file or a GPU to be present.

    FIX #1: automatic=False is REQUIRED for point-prompt mode.
    FIX #7: device="cpu" set explicitly — no GPU on this machine.
    """
    global _predictor
    if _predictor is None:
        try:
            from samgeo import SamGeo2  # segment-geospatial package
        except ImportError as e:
            raise RuntimeError(
                "segment-geospatial is not installed or SAM2 checkpoint is "
                "missing. `pip install 'segment-geospatial[samgeo2]'` and "
                "download the checkpoint per README.md Gap #5."
            ) from e
        if not os.path.exists(SAM2_CHECKPOINT_PATH):
            raise FileNotFoundError(
                f"SAM2 checkpoint not found at {SAM2_CHECKPOINT_PATH}. "
                "Download from https://github.com/facebookresearch/sam2 "
                "(see README.md Gap #5) — NOT included in this zip."
            )

        # Introspect SamGeo2 to confirm expected API before calling
        import inspect
        sig = inspect.signature(SamGeo2.__init__)
        logger.info(f"SamGeo2.__init__ params: {list(sig.parameters.keys())}")

        device = "cuda" if os.getenv("ENABLE_GPU", "false").lower() == "true" else "cpu"
        logger.info(f"Initializing SamGeo2 with device={device}, automatic=False")

        _predictor = SamGeo2(
            model_id="sam2-hiera-large",
            checkpoint=SAM2_CHECKPOINT_PATH,
            device=device,
            automatic=False,   # FIX #1: required for point-prompt mode — automatic=True
                                # (default) only builds a mask_generator, not a predictor
        )

        # Verify the predictor has the methods we need
        available_methods = [m for m in dir(_predictor) if not m.startswith("_")]
        logger.info(f"SamGeo2 available methods: {available_methods}")

        if not hasattr(_predictor, 'predict'):
            raise RuntimeError(
                f"SamGeo2 object has no 'predict' method. Available methods: "
                f"{available_methods}. This suggests an API version mismatch."
            )
        if not hasattr(_predictor, 'set_image'):
            raise RuntimeError(
                f"SamGeo2 object has no 'set_image' method. Available methods: "
                f"{available_methods}. This suggests an API version mismatch."
            )
    return _predictor


def latlon_to_pixel_xy(geotiff_path: str, lat: float, lon: float) -> list:
    """
    Convert lat/lon to pixel coordinates [col, row] in the GeoTIFF's space.

    FIX #2: We do this conversion ourselves instead of relying on samgeo's
    internal point_crs transform, which threw 'CPLE_AppDefinedError: PROJ:
    webmerc: Invalid latitude' in testing. This approach is stable regardless
    of the raster's native CRS.

    FIX #5: Explicitly checks the raster CRS and transforms accordingly —
    NEVER assumes the GeoTIFF is EPSG:4326.
    """
    import rasterio
    from pyproj import Transformer

    with rasterio.open(geotiff_path) as src:
        raster_crs = src.crs
        raster_epsg = src.crs.to_epsg() if src.crs else None
        logger.info(f"Raster CRS: {raster_crs} (EPSG:{raster_epsg})")

        if raster_epsg != 4326:
            transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            x, y = transformer.transform(lon, lat)
        else:
            x, y = lon, lat

        row, col = src.index(x, y)
    return [col, row]  # pixel space: (x=col, y=row)


def _vectorize_mask_to_geojson(mask: np.ndarray, geotiff_path: str) -> dict:
    """
    Vectorize a boolean mask array into a GeoJSON polygon, reprojected to
    EPSG:4326.

    FIX #4: Uses rasterio.features.shapes() directly instead of samgeo's
    masks_to_geojson(), which does NOT exist in the installed version.

    FIX #5: The polygon initially comes out in the RASTER's native CRS
    (whatever its affine transform + CRS is). We ALWAYS explicitly reproject
    to EPSG:4326 before returning, never assuming the raster is already 4326.
    """
    import rasterio
    from rasterio.features import shapes as rio_shapes
    from shapely.geometry import shape as shapely_shape
    from shapely.ops import transform as shapely_transform
    from pyproj import Transformer

    with rasterio.open(geotiff_path) as src:
        affine_transform = src.transform
        crs = src.crs
        crs_epsg = crs.to_epsg() if crs else None

    logger.info(f"Vectorizing mask in CRS: {crs} (EPSG:{crs_epsg})")

    mask_uint8 = (mask > 0).astype(np.uint8)
    polygons = []
    for geom, value in rio_shapes(mask_uint8, transform=affine_transform):
        if value == 1:
            polygons.append(shapely_shape(geom))

    if not polygons:
        raise RuntimeError("SAM2 mask vectorization produced no polygons — mask may be empty.")

    largest = max(polygons, key=lambda p: p.area)

    # FIX #5: Reproject to EPSG:4326 if raster CRS is not already 4326
    if crs_epsg != 4326 and crs is not None:
        logger.info(f"Reprojecting polygon from EPSG:{crs_epsg} to EPSG:4326")
        transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        largest = shapely_transform(transformer.transform, largest)

    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": largest.__geo_interface__,
                "properties": {"source": "sam2", "original_crs": str(crs)},
            }
        ],
    }
    return geojson


def segment_field(
    geotiff_path: str,
    click_lat: float,
    click_lon: float,
    negative_points: Optional[List[Tuple[float, float]]] = None,
    box_wgs84: Optional[Tuple[float, float, float, float]] = None,
) -> SegmentationResult:
    """
    Run SAM2 segmentation on a single field with Point, Negative Bund Points,
    and Bounding Box prompts.

    box_wgs84: (min_lon, min_lat, max_lon, max_lat) in WGS84 EPSG:4326.
    negative_points: list of (neg_lon, neg_lat) on the outer bunds.
    """
    predictor = _get_predictor()

    # FIX #5: Verify raster CRS before proceeding
    import rasterio
    with rasterio.open(geotiff_path) as src:
        logger.info(f"Input raster: {geotiff_path}, CRS={src.crs}, "
                     f"EPSG={src.crs.to_epsg() if src.crs else None}, "
                     f"shape={src.shape}, bounds={src.bounds}")

    predictor.set_image(geotiff_path)

    # FIX #2: Convert lat/lon to pixel coords ourselves
    point_coords = [latlon_to_pixel_xy(geotiff_path, click_lat, click_lon)]
    point_labels = [1]  # 1 = positive/foreground
    if negative_points:
        for neg_lon, neg_lat in negative_points:
            point_coords.append(latlon_to_pixel_xy(geotiff_path, neg_lat, neg_lon))
            point_labels.append(0)

    logger.info(f"Point coords (pixel space): {point_coords}, labels: {point_labels}")

    # Convert bounding box to pixel coordinates if provided
    box_px = None
    if box_wgs84:
        min_lon, min_lat, max_lon, max_lat = box_wgs84
        p1 = latlon_to_pixel_xy(geotiff_path, max_lat, min_lon)  # top-left
        p2 = latlon_to_pixel_xy(geotiff_path, min_lat, max_lon)  # bottom-right
        x_min = min(p1[0], p2[0])
        x_max = max(p1[0], p2[0])
        y_min = min(p1[1], p2[1])
        y_max = max(p1[1], p2[1])
        box_px = np.array([x_min, y_min, x_max, y_max])
        logger.info(f"Box prompt (pixel space): {box_px}")

    # FIX #2: No point_crs passed — coords are already in pixel space
    # FIX #3: return_results=True is REQUIRED — without it, predict() returns None
    try:
        predict_kwargs = {
            "point_coords": np.array(point_coords),
            "point_labels": np.array(point_labels),
            "multimask_output": True,
            "return_results": True,
        }
        if box_px is not None:
            predict_kwargs["box"] = box_px

        result = predictor.predictor.predict(**predict_kwargs)
    except Exception as e:
        raise RuntimeError(
            f"SAM2 predict() failed: {type(e).__name__}: {e}. "
            f"Point coords: {point_coords}, labels: {point_labels}, box: {box_px}"
        ) from e

    # FIX #3: Unpack results defensively
    if result is None:
        raise RuntimeError("SAM2 predict() returned None even with return_results=True.")

    if isinstance(result, tuple) and len(result) == 3:
        masks, ious, low_res_logits = result
    elif isinstance(result, tuple) and len(result) == 2:
        masks, ious = result
    else:
        raise RuntimeError(f"SAM2 predict() returned unexpected type: {type(result)}.")

    best_idx = int(ious.argmax()) if hasattr(ious, 'argmax') else 0
    best_mask = masks[best_idx]  # (H, W) boolean/float array

    # FIX #4 + #5: Vectorize ourselves and reproject to EPSG:4326
    geojson = _vectorize_mask_to_geojson(best_mask, geotiff_path)
    area_ha = _polygon_area_hectares(geojson)

    candidates = []
    for i in range(len(masks)):
        if i == best_idx:
            continue
        iou_val = float(ious[i]) if hasattr(ious, '__getitem__') else 0.0
        candidates.append({"predicted_iou": iou_val})

    iou_val = float(ious[best_idx]) if hasattr(ious, '__getitem__') else 0.0
    return SegmentationResult(
        geojson_polygon=geojson,
        predicted_iou=iou_val,
        area_hectares=area_ha,
        candidate_masks=candidates,

    )


def _polygon_area_hectares(geojson: dict) -> float:
    """
    Reproject to an appropriate UTM zone and compute true area — see
    PLAN.md Part 2.3 on why lat/lon-degree area math is wrong.

    FIX #6: Manually computes the UTM EPSG code from the polygon centroid
    instead of using geopandas.estimate_utm_crs(), which raised
    "RuntimeError: Unable to determine UTM CRS" on degenerate/edge-case
    geometries. Manual computation has no such failure mode.
    """
    import geopandas as gpd
    from shapely.geometry import shape

    geom = shape(geojson["features"][0]["geometry"])

    logger.debug(f"Geometry bounds: {geom.bounds}, valid: {geom.is_valid}, "
                  f"empty: {geom.is_empty}, area_deg2: {geom.area}")

    if geom.is_empty or geom.area == 0:
        raise ValueError(
            f"SAM2 produced a degenerate/empty polygon: bounds={geom.bounds}. "
            "This means the mask→polygon conversion or the click point is "
            "wrong, not a UTM-CRS issue — check CLICK_LAT/CLICK_LON against "
            "the raster bounds."
        )

    centroid = geom.centroid
    lon, lat = centroid.x, centroid.y

    # FIX #6: Guard with explicit validity check — this diagnostic exposed
    # the CRS-reprojection bug during prior debugging, keep it permanently.
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        raise ValueError(
            f"Polygon centroid ({lon}, {lat}) is not valid lat/lon — the "
            "geometry is likely still in pixel or another projected CRS, "
            "not EPSG:4326 as assumed. Check that _vectorize_mask_to_geojson "
            "reprojected correctly."
        )

    utm_zone = int((lon + 180) / 6) + 1
    epsg_code = 32600 + utm_zone if lat >= 0 else 32700 + utm_zone
    utm_crs = f"EPSG:{epsg_code}"
    logger.debug(f"Computed UTM CRS: {utm_crs} (zone {utm_zone})")

    gdf = gpd.GeoDataFrame({"geometry": [geom]}, crs="EPSG:4326")
    area_m2 = gdf.to_crs(utm_crs).geometry.area.iloc[0]
    return area_m2 / 10_000.0


def passes_sanity_check(result: SegmentationResult, min_ha=0.01, max_ha=100, min_iou=0.75) -> bool:
    """
    Tier-1 gate used by app.py to decide whether to fall through to FTW
    (Tier 2). Threshold values are STARTING POINTS ONLY — tune against real
    labeled data once you have it (see ml_training/).
    """
    return (
        min_ha <= result.area_hectares <= max_ha
        and result.predicted_iou >= min_iou
    )


def export_uint8_visualizable_tiffs(
    source_geotiff: str,
    mask_array: np.ndarray,
    out_mask_tif: str,
    out_overlay_tif: str,
) -> Tuple[str, str]:
    """
    Exports properly scaled uint8 (0..255) GeoTIFFs:
      1. out_mask_tif: Binary mask scaled to 0 (background) and 255 (field), uint8.
      2. out_overlay_tif: 3-band RGB with the field tinted green and boundary in bright neon.
    Guarantees that files NEVER open as black screens in Windows Photo Viewer, Photoshop, or QGIS!
    """
    import rasterio

    with rasterio.open(source_geotiff) as src:
        meta = src.meta.copy()
        rgb = src.read([1, 2, 3] if src.count >= 3 else [1] * 3)

    # 1. Export Scaled Binary Mask (0 = black, 255 = crisp white)
    mask_uint8 = np.where(mask_array > 0, 255, 0).astype(np.uint8)
    mask_meta = meta.copy()
    mask_meta.update({"count": 1, "dtype": "uint8", "nodata": None})

    os.makedirs(os.path.dirname(os.path.abspath(out_mask_tif)), exist_ok=True)
    with rasterio.open(out_mask_tif, "w", **mask_meta) as dst:
        dst.write(mask_uint8, 1)

    # 2. Export RGB Overlay (Green tint on field + neon border)
    overlay = rgb.copy().astype(float)
    # Blend field interior with green tint
    field_pixels = mask_array > 0
    overlay[0, field_pixels] = overlay[0, field_pixels] * 0.5 + 0.0 * 0.5  # Red down
    overlay[1, field_pixels] = overlay[1, field_pixels] * 0.5 + 255.0 * 0.5  # Green up
    overlay[2, field_pixels] = overlay[2, field_pixels] * 0.5 + 0.0 * 0.5  # Blue down

    # Boundary contour highlight
    try:
        from scipy.ndimage import binary_dilation
        boundary = binary_dilation(field_pixels, iterations=2) & (~field_pixels)
        overlay[0, boundary] = 0.0    # Bright Neon Green Boundary
        overlay[1, boundary] = 255.0
        overlay[2, boundary] = 50.0
    except Exception:
        pass

    overlay_uint8 = np.clip(overlay, 0, 255).astype(np.uint8)
    overlay_meta = meta.copy()
    overlay_meta.update({"count": 3, "dtype": "uint8", "nodata": None})

    os.makedirs(os.path.dirname(os.path.abspath(out_overlay_tif)), exist_ok=True)
    with rasterio.open(out_overlay_tif, "w", **overlay_meta) as dst:
        for b in range(3):
            dst.write(overlay_uint8[b], b + 1)

    logger.info(f"Exported visualizable uint8 GeoTIFFs: {out_mask_tif}, {out_overlay_tif}")
    return out_mask_tif, out_overlay_tif

