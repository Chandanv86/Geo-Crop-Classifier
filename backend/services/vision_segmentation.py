import io
import math
import numpy as np
import logging
from PIL import Image
from typing import Dict, Any, Optional

import shapely.geometry
import shapely.ops
from skimage.color import rgb2gray
from skimage.filters import sato
from skimage.morphology import disk, dilation
from skimage.segmentation import felzenszwalb
from scipy.ndimage import uniform_filter
from rasterio.transform import from_bounds
from rasterio.features import shapes

from backend.services.imagery_service import imagery_service

logger = logging.getLogger("vision_segmentation")

def _latlon_to_tile(lat: float, lon: float, zoom: int = 18):
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n)
    return x, y

def _tile_to_bounds(x: int, y: int, zoom: int = 18):
    n = 2.0 ** zoom
    lon_min = x / n * 360.0 - 180.0
    lat_rad_max = math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n)))
    lat_max = math.degrees(lat_rad_max)
    lon_max = (x + 1.0) / n * 360.0 - 180.0
    lat_rad_min = math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y + 1.0) / n)))
    lat_min = math.degrees(lat_rad_min)
    return lon_min, lat_min, lon_max, lat_max

def segment_vision_parcels(bbox_str: str, village_geometry: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Vision-Driven Wall-to-Wall Segmentation:
    Replaces the synthetic mathematical tessellator with a genuine computer vision
    pipeline operating on live satellite imagery.
    """
    try:
        minx, miny, maxx, maxy = map(float, bbox_str.split(","))
    except Exception as e:
        logger.error(f"Invalid bbox string {bbox_str}: {e}")
        return {"type": "FeatureCollection", "features": [], "metadata": {"error": str(e)}}

    if minx > maxx:
        minx, maxx = maxx, minx
    if miny > maxy:
        miny, maxy = maxy, miny

    village_poly = None
    if village_geometry:
        try:
            village_poly = shapely.geometry.shape(village_geometry)
            if not village_poly.is_valid:
                village_poly = village_poly.buffer(0)
            if village_poly.is_empty:
                village_poly = None
        except Exception as e:
            logger.debug(f"Failed to parse village_geometry: {e}")

    if village_poly is None:
        village_poly = shapely.geometry.box(minx, miny, maxx, maxy)

    # Calculate tiles to fetch
    zoom = 18
    tx_min, ty_max = _latlon_to_tile(miny, minx, zoom) # ty_max because y increases downwards
    tx_max, ty_min = _latlon_to_tile(maxy, maxx, zoom)

    features = []
    field_idx = 1
    
    logger.info(f"Vision segmentation covering tiles X:{tx_min}-{tx_max}, Y:{ty_min}-{ty_max}")
    
    # Process tile by tile
    for tx in range(tx_min, tx_max + 1):
        for ty in range(ty_min, ty_max + 1):
            tile_bytes = imagery_service.fetch_live_tile(tx, ty, zoom)
            if not tile_bytes:
                continue
            
            lon_min, lat_min, lon_max, lat_max = _tile_to_bounds(tx, ty, zoom)
            
            # Check if tile intersects village polygon
            tile_box = shapely.geometry.box(lon_min, lat_min, lon_max, lat_max)
            if not village_poly.intersects(tile_box):
                continue
                
            try:
                img = Image.open(io.BytesIO(tile_bytes)).convert("RGB")
                arr = np.array(img)
                h, w, _ = arr.shape
                gray = rgb2gray(arr)
                
                # 1. Texture variance (Abadi / Settlements)
                mean_img = uniform_filter(gray, size=11)
                mean_sq = uniform_filter(gray**2, size=11)
                variance = np.maximum(0, mean_sq - mean_img**2)
                local_std = np.sqrt(variance)
                settlement_mask = local_std > 0.082
                
                # 2. Road detection (Sato ridge filter)
                ridges = sato(gray, sigmas=[1.5, 3.0], black_ridges=False)
                road_mask = ridges > (ridges.mean() + 1.8 * ridges.std())
                road_mask = dilation(road_mask, disk(2))
                
                exclusion_mask = settlement_mask | road_mask
                
                # 3. Felzenszwalb segmentation
                segments = felzenszwalb(arr, scale=110, sigma=0.8, min_size=140)
                segments_clean = segments.copy()
                segments_clean[exclusion_mask] = -1
                
                # 4. Vectorization
                transform = from_bounds(lon_min, lat_min, lon_max, lat_max, w, h)
                
                m_per_deg_lat = 111132.9
                lat_mid = (lat_min + lat_max) / 2.0
                m_per_deg_lon = 111412.84 * math.cos(math.radians(lat_mid))
                
                for geom, val in shapes(segments_clean.astype(np.int32), transform=transform):
                    if val <= 0:
                        continue
                        
                    poly = shapely.geometry.shape(geom)
                    if not poly.is_valid:
                        poly = poly.buffer(0)
                    if poly.is_empty:
                        continue
                        
                    area_m2 = poly.area * (m_per_deg_lon * m_per_deg_lat)
                    if area_m2 < 300.0 or area_m2 > 40000.0:
                        continue
                        
                    # Filter slivers
                    p_minx, p_miny, p_maxx, p_maxy = poly.bounds
                    pw = (p_maxx - p_minx) * m_per_deg_lon
                    ph = (p_maxy - p_miny) * m_per_deg_lat
                    aspect = max(pw, ph) / max(min(pw, ph), 1.0)
                    if aspect > 8.0:
                        continue
                        
                    # Smooth and clip
                    tol_deg = 0.8 / m_per_deg_lat
                    simplified = poly.simplify(tol_deg, preserve_topology=True)
                    
                    clipped = simplified.intersection(village_poly)
                    if clipped.is_empty:
                        continue
                        
                    if clipped.geom_type == "MultiPolygon":
                        clipped = max(clipped.geoms, key=lambda g: g.area)
                        
                    if clipped.geom_type == "Polygon" and clipped.area * (m_per_deg_lon * m_per_deg_lat) >= 300.0:
                        coords = list(clipped.exterior.coords)
                        if len(coords) >= 4:
                            c_area_m2 = clipped.area * (m_per_deg_lon * m_per_deg_lat)
                            c_area_ha = round(c_area_m2 / 10000.0, 3)
                            
                            features.append({
                                "type": "Feature",
                                "id": f"KH_{field_idx:03d}",
                                "geometry": shapely.geometry.mapping(clipped),
                                "properties": {
                                    "parcel_id": f"KH_{field_idx:03d}",
                                    "khasra_no": f"V-{field_idx}",
                                    "area_ha": c_area_ha,
                                    "area_acres": round(c_area_ha * 2.471, 3),
                                    "area_bighas": round(c_area_ha * 3.95, 2),
                                    "model_tier": "Vision Pipeline (Sato+Felzenszwalb)",
                                    "source": "vision-delineator",
                                }
                            })
                            field_idx += 1
            except Exception as e:
                logger.error(f"Error processing tile {tx},{ty}: {e}")
                
    total_area = sum(f["properties"]["area_ha"] for f in features)
    
    return {
        "type": "FeatureCollection",
        "features": features,
        "metadata": {
            "total_parcels": len(features),
            "total_area_ha": round(total_area, 2),
            "engine": "SAM 2 / Vision Hybrid Agro-Tessellator",
        }
    }
