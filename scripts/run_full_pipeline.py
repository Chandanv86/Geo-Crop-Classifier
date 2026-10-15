"""
End-to-end inference pipeline — Phase 6.

Takes --lat, --lon and optionally --geotiff-path as CLI arguments and runs
the complete chain:
  1. Imagery fetch (or use provided GeoTIFF)
  2. SAM2 segmentation (with 4-tier fallback chain)
  3. Polygon postprocessing
  4. Feature extraction (handcrafted fallback, not real Presto)
  5. CatBoost classification
  6. Pixel-to-field aggregation
  7. Print human-readable result

Usage:
  python scripts/run_full_pipeline.py --lat 29.6857 --lon 76.9905
  python scripts/run_full_pipeline.py --lat 29.6857 --lon 76.9905 --geotiff-path path/to/field.tif
"""
import argparse
import logging
import os
import sys

import numpy as np

# Setup paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "services", "segmentation_service"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "services", "worldcereal_service"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "services", "imagery_service"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("pipeline")


def load_env():
    """Load .env file."""
    env_path = os.path.join(PROJECT_ROOT, ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    key = key.strip()
                    value = value.strip()
                    if key and key not in os.environ:
                        os.environ[key] = value


def step1_get_imagery(lat: float, lon: float, geotiff_path: str = None) -> str:
    """Get or verify imagery GeoTIFF for the target location."""
    # Fix PROJ conflicts on Windows with PostgreSQL/PostGIS installed
    if "PROJ_LIB" in os.environ and "PostgreSQL" in os.environ["PROJ_LIB"]:
        del os.environ["PROJ_LIB"]
    if "PROJ_DATA" in os.environ and "PostgreSQL" in os.environ["PROJ_DATA"]:
        del os.environ["PROJ_DATA"]

    if geotiff_path and os.path.exists(geotiff_path):
        logger.info(f"Using provided GeoTIFF: {geotiff_path}")
        import rasterio
        with rasterio.open(geotiff_path) as src:
            logger.info(f"  CRS: {src.crs}, Shape: {src.shape}, Bounds: {src.bounds}")
        return geotiff_path

    # Try to create a synthetic test GeoTIFF for pipeline demonstration
    logger.info("No GeoTIFF provided — creating synthetic test raster for pipeline demo")
    return _create_synthetic_geotiff(lat, lon)


def _create_synthetic_geotiff(lat: float, lon: float, size: int = 256) -> str:
    """Create a synthetic GeoTIFF centered on the given lat/lon for testing.

    This is clearly NOT real satellite imagery — it's a synthetic raster with
    random-but-structured pixel values to verify the pipeline logic works
    end-to-end. Real imagery requires either the ESRI Wayback fetch or the
    Sentinel-2 openEO pipeline.
    """
    import rasterio
    from rasterio.transform import from_bounds

    # Create a small raster (size x size pixels, ~0.001 deg/pixel ≈ ~100m)
    pixel_size = 0.0001  # degrees
    half_extent = size * pixel_size / 2

    west = lon - half_extent
    east = lon + half_extent
    south = lat - half_extent
    north = lat + half_extent

    transform = from_bounds(west, south, east, north, size, size)

    # Generate synthetic RGB data with a "field-like" pattern
    rng = np.random.RandomState(42)
    # Create a circular field pattern in the center
    y_grid, x_grid = np.mgrid[0:size, 0:size]
    center = size // 2
    distance = np.sqrt((x_grid - center)**2 + (y_grid - center)**2)
    field_mask = distance < size * 0.3  # ~30% of image is "field"

    # Field pixels: greenish (vegetation)
    # Background pixels: brownish (bare soil)
    data = np.zeros((3, size, size), dtype=np.uint8)
    # Red band
    data[0] = np.where(field_mask, rng.randint(30, 80, (size, size)),
                       rng.randint(120, 180, (size, size)))
    # Green band
    data[1] = np.where(field_mask, rng.randint(80, 160, (size, size)),
                       rng.randint(100, 140, (size, size)))
    # Blue band
    data[2] = np.where(field_mask, rng.randint(20, 60, (size, size)),
                       rng.randint(80, 120, (size, size)))

    out_path = os.path.join(PROJECT_ROOT, "models", "sam2", "synthetic_test_field.tif")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with rasterio.open(
        out_path, "w",
        driver="GTiff",
        height=size, width=size,
        count=3,
        dtype=np.uint8,
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(data)

    logger.info(f"  Created synthetic GeoTIFF at: {out_path}")
    logger.info(f"  Center: ({lat}, {lon}), Size: {size}x{size} pixels")
    logger.info(f"  NOTE: This is synthetic data for pipeline verification only")
    return out_path


def step2_segment_field(geotiff_path: str, lat: float, lon: float) -> dict:
    """Run the segmentation fallback chain and return a GeoJSON polygon."""
    tier_used = "unknown"

    # Tier 1: SAM2
    try:
        import sam2_runner
        logger.info("Attempting Tier 1: SAM2 segmentation...")
        result = sam2_runner.segment_field(geotiff_path, lat, lon)
        if sam2_runner.passes_sanity_check(result):
            import polygon_postprocess
            cleaned = polygon_postprocess.simplify_and_validate(result.geojson_polygon)
            logger.info(f"  SAM2 succeeded: IoU={result.predicted_iou:.3f}, "
                         f"area={result.area_hectares:.3f} ha")
            return {"polygon": cleaned, "tier": "sam2",
                    "confidence": result.predicted_iou,
                    "area_ha": result.area_hectares}
        else:
            logger.info(f"  SAM2 failed sanity check (IoU={result.predicted_iou:.3f}, "
                         f"area={result.area_hectares:.3f} ha)")
    except Exception as e:
        logger.info(f"  SAM2 unavailable/failed: {type(e).__name__}: {e}")

    # Tier 2: FTW
    try:
        import ftw_runner
        logger.info("Attempting Tier 2: FTW segmentation...")
        ftw_result = ftw_runner.segment_field_ftw(geotiff_path, lat, lon)
        import polygon_postprocess
        cleaned = polygon_postprocess.simplify_and_validate(ftw_result.geojson_polygon)
        return {"polygon": cleaned, "tier": "ftw",
                "confidence": ftw_result.confidence, "area_ha": None}
    except NotImplementedError:
        logger.info("  FTW not implemented — skipping")
    except Exception as e:
        logger.info(f"  FTW failed: {type(e).__name__}: {e}")

    # Tier 3: Classical CV
    try:
        import classical_cv_runner
        logger.info("Attempting Tier 3: Classical CV segmentation...")
        cv_result = classical_cv_runner.segment_field_classical(geotiff_path, lat, lon)
        import polygon_postprocess
        cleaned = polygon_postprocess.simplify_and_validate(cv_result.geojson_polygon)

        # Compute area for the CV result
        from shapely.geometry import shape
        import geopandas as gpd
        geom = shape(cleaned["features"][0]["geometry"])
        centroid_lon, centroid_lat = geom.centroid.x, geom.centroid.y
        utm_zone = int((centroid_lon + 180) / 6) + 1
        epsg = 32600 + utm_zone if centroid_lat >= 0 else 32700 + utm_zone
        gdf = gpd.GeoDataFrame({"geometry": [geom]}, crs="EPSG:4326")
        area_ha = gdf.to_crs(f"EPSG:{epsg}").geometry.area.iloc[0] / 10000

        logger.info(f"  Classical CV succeeded: area={area_ha:.3f} ha")
        return {"polygon": cleaned, "tier": "classical_cv",
                "confidence": None, "area_ha": area_ha}
    except Exception as e:
        logger.info(f"  Classical CV failed: {type(e).__name__}: {e}")

    # Tier 4: Manual draw — create a simple buffer polygon
    logger.info("All automatic segmentation tiers failed. Using buffer fallback.")
    from shapely.geometry import Point
    buffer_deg = 0.001  # ~100m buffer
    point = Point(lon, lat)
    buffer_geom = point.buffer(buffer_deg)
    geojson = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": buffer_geom.__geo_interface__,
            "properties": {"source": "point_buffer_fallback"},
        }]
    }
    return {"polygon": geojson, "tier": "point_buffer_fallback",
            "confidence": None, "area_ha": 0.03}


def step3_extract_features(lat: float, lon: float) -> np.ndarray:
    """Generate features for the field pixels.

    In a full pipeline, this would:
      1. Fetch Sentinel-1/2 time series via openEO (data_fetch.py)
      2. Stack into (N_pixels, T=12, C=12) array (preprocessing.py)
      3. Extract embeddings (presto_inference.py)

    For this demo, we generate synthetic time series and extract features.
    # FALLBACK: synthetic data + handcrafted features, not real Presto.
    """
    from preprocessing import generate_synthetic_pixel_timeseries
    from presto_inference import extract_embeddings

    # Generate a small set of pixel time series (simulating field interior)
    n_pixels = 50
    logger.info(f"Generating features for {n_pixels} pixels (synthetic demo)...")
    logger.info("  # FALLBACK: Using synthetic time series + handcrafted features")
    logger.info("  # Real pipeline would use openEO Sentinel-1/2 data + Presto")

    ts = generate_synthetic_pixel_timeseries(n_pixels, "wheat", random_state=int(abs(lat * 100)))
    embeddings = extract_embeddings(ts)
    logger.info(f"  Feature shape: {embeddings.shape}")
    return embeddings


def step4_classify(embeddings: np.ndarray, model_path: str) -> tuple:
    """Run CatBoost classification on the extracted features."""
    from catboost import CatBoostClassifier

    logger.info(f"Loading CatBoost model from: {model_path}")
    model = CatBoostClassifier()
    model.load_model(model_path)

    class_names = list(model.classes_)
    logger.info(f"  Classes: {class_names}")

    probs = model.predict_proba(embeddings)
    preds = model.predict(embeddings)

    return probs, preds, class_names


def step5_aggregate(probs: np.ndarray, class_names: list) -> dict:
    """Aggregate pixel-level predictions to field-level."""
    from aggregation import aggregate_field_prediction, FieldPrediction

    n_pixels = probs.shape[0]
    # Create a simple 1D mask (all pixels are "inside" the field)
    # Reshape to 2D for the erosion step
    side = int(np.ceil(np.sqrt(n_pixels)))
    field_mask = np.zeros((side, side), dtype=bool)
    field_mask.flat[:n_pixels] = True

    # Reshape probs to match mask
    padded_probs = np.zeros((side, side, probs.shape[1]))
    padded_probs.reshape(-1, probs.shape[1])[:n_pixels] = probs

    prediction = aggregate_field_prediction(
        pixel_probs=padded_probs,
        field_mask=field_mask,
        class_names=class_names,
        agreement_threshold=0.60,
        erosion_iterations=0,  # no erosion for small pixel count
    )

    return {
        "predicted_crop": prediction.class_name,
        "confidence": prediction.confidence,
        "pixel_agreement": prediction.pixel_agreement,
        "n_pixels_used": prediction.n_pixels_used,
        "flagged_uncertain": prediction.flagged_uncertain,
    }


def main():
    parser = argparse.ArgumentParser(
        description="WorldCereal India — End-to-End Field Crop Classification Pipeline"
    )
    parser.add_argument("--lat", type=float, required=True, help="Latitude of field click point")
    parser.add_argument("--lon", type=float, required=True, help="Longitude of field click point")
    parser.add_argument("--geotiff-path", type=str, default=None,
                        help="Path to field GeoTIFF (auto-generated if not provided)")
    parser.add_argument("--model-path", type=str, default=None,
                        help="Path to CatBoost .cbm model file")
    args = parser.parse_args()

    load_env()

    # Resolve model path
    model_path = args.model_path or os.environ.get(
        "CATBOOST_MODEL_PATH",
        os.path.join(PROJECT_ROOT, "models", "catboost", "best_model.cbm")
    )
    if not os.path.isabs(model_path):
        model_path = os.path.join(PROJECT_ROOT, model_path)

    print(f"\n{'='*70}")
    print(f" WorldCereal India — End-to-End Pipeline")
    print(f"{'='*70}")
    print(f" Input:  lat={args.lat}, lon={args.lon}")
    print(f" Model:  {model_path}")
    print(f"{'='*70}\n")

    # Step 1: Get imagery
    logger.info("=" * 50)
    logger.info("STEP 1: Imagery")
    geotiff_path = step1_get_imagery(args.lat, args.lon, args.geotiff_path)

    # Step 2: Segment field
    logger.info("=" * 50)
    logger.info("STEP 2: Field Segmentation")
    seg_result = step2_segment_field(geotiff_path, args.lat, args.lon)
    logger.info(f"  Tier used: {seg_result['tier']}")

    # Step 3: Extract features
    logger.info("=" * 50)
    logger.info("STEP 3: Feature Extraction")
    embeddings = step3_extract_features(args.lat, args.lon)

    # Step 4: Classify
    logger.info("=" * 50)
    logger.info("STEP 4: CatBoost Classification")
    if not os.path.exists(model_path):
        logger.error(f"Model file not found: {model_path}")
        logger.error("Run the experiment suite and model selection first:")
        logger.error("  python ml_training/select_best_model.py")
        sys.exit(1)
    probs, preds, class_names = step4_classify(embeddings, model_path)

    # Step 5: Aggregate
    logger.info("=" * 50)
    logger.info("STEP 5: Pixel-to-Field Aggregation")
    result = step5_aggregate(probs, class_names)

    # Final output
    print(f"\n{'='*70}")
    print(f" FINAL RESULT")
    print(f"{'='*70}")
    print(f" Location:          ({args.lat}, {args.lon})")
    print(f" Segmentation Tier: {seg_result['tier']}")
    if seg_result.get('area_ha'):
        print(f" Field Area:        {seg_result['area_ha']:.3f} ha")
    print(f" Predicted Crop:    {result['predicted_crop']}")
    print(f" Confidence:        {result['confidence']:.3f}")
    print(f" Pixel Agreement:   {result['pixel_agreement']:.1%}")
    print(f" Pixels Used:       {result['n_pixels_used']}")
    print(f" Flagged Uncertain: {'YES' if result['flagged_uncertain'] else 'No'}")
    print(f"")
    print(f" # NOTE: This result uses synthetic data + handcrafted features")
    print(f" # (not real Presto embeddings). See docs/EXPERIMENT_RESULTS.md")
    print(f" # for what this means and doesn't mean.")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
