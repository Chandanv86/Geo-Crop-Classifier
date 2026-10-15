"""
Imagery Service
Fetches real high-resolution satellite imagery for parcel extraction and classification.
Supports live high-res tile fetching (Google Satellite / Esri World Imagery),
local reference rasters (Karnal), and geo-registered GeoTIFF generation.
"""
from __future__ import annotations

import io
import logging
import math
import os
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import httpx
import numpy as np
from PIL import Image

from backend.config import settings

logger = logging.getLogger("imagery_service")


def latlon_to_tile(lat: float, lon: float, zoom: int = 19) -> Tuple[int, int]:
    """Convert WGS84 lat/lon to slippy map tile x, y coordinates."""
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n)
    return x, y


def tile_to_bounds(x: int, y: int, zoom: int = 19) -> Tuple[float, float, float, float]:
    """Convert slippy tile x, y, z to WGS84 bounding box (minx, miny, maxx, maxy)."""
    n = 2.0 ** zoom
    lon_min = x / n * 360.0 - 180.0
    lat_rad_max = math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n)))
    lat_max = math.degrees(lat_rad_max)
    lon_max = (x + 1.0) / n * 360.0 - 180.0
    lat_rad_min = math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y + 1.0) / n)))
    lat_min = math.degrees(lat_rad_min)
    return lon_min, lat_min, lon_max, lat_max


class ImageryService:
    def __init__(self):
        self.cache_dir = settings.IMAGERY_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._tile_cache: Dict[str, bytes] = {}

    def is_inside_karnal_reference(self, lat: float, lon: float) -> bool:
        """Check if coordinates fall inside the offline Karnal reference TIFF bounds."""
        return 76.945 <= lon <= 76.980 and 29.665 <= lat <= 29.700

    def fetch_live_tile(self, x: int, y: int, zoom: int = 19) -> Optional[bytes]:
        """Fetch high-resolution satellite imagery tile bytes from live endpoints."""
        cache_key = f"{zoom}_{x}_{y}"
        disk_file = self.cache_dir / f"tile_{cache_key}.jpg"

        if disk_file.exists():
            try:
                return disk_file.read_bytes()
            except Exception:
                pass

        if cache_key in self._tile_cache:
            return self._tile_cache[cache_key]

        # 1. Primary: Google High-Res Satellite tile service
        tile_urls = [
            f"https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={zoom}",
            f"https://mt2.google.com/vt/lyrs=s&x={x}&y={y}&z={zoom}",
            f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{y}/{x}",
        ]

        for url in tile_urls:
            try:
                with httpx.Client(timeout=8.0) as client:
                    resp = client.get(url, headers={"User-Agent": "WorldCereal-India/2.0"})
                    if resp.status_code == 200 and len(resp.content) > 1000:
                        content = resp.content
                        self._tile_cache[cache_key] = content
                        try:
                            disk_file.write_bytes(content)
                        except Exception:
                            pass
                        return content
            except Exception as e:
                logger.debug(f"Tile fetch failed for {url}: {e}")

        return None

    def get_imagery_for_point(
        self, lat: float, lon: float, zoom: int = 19, tile_radius: int = 1
    ) -> Dict[str, Any]:
        """
        Returns a geo-registered GeoTIFF covering the requested point.
        Uses local Karnal reference raster if coordinates match, otherwise
        fetches live sub-meter satellite tiles.
        """
        # If coordinates fall inside local Karnal reference raster, use it
        if self.is_inside_karnal_reference(lat, lon) and settings.SAMPLE_TIFF_PATH.exists():
            return {
                "geotiff_path": str(settings.SAMPLE_TIFF_PATH),
                "release_date": "2024-03-15",
                "source": "local_karnal_reference",
                "lat": lat,
                "lon": lon,
            }

        # Otherwise fetch live high-resolution satellite tile
        tx, ty = latlon_to_tile(lat, lon, zoom)
        tile_bytes = self.fetch_live_tile(tx, ty, zoom)

        out_tif = self.cache_dir / f"live_{zoom}_{tx}_{ty}.tif"
        if out_tif.exists():
            return {
                "geotiff_path": str(out_tif),
                "release_date": "2024-10-01",
                "source": "live_satellite_tiles",
                "lat": lat,
                "lon": lon,
            }

        if tile_bytes:
            try:
                import rasterio
                from rasterio.transform import from_origin

                img = Image.open(io.BytesIO(tile_bytes)).convert("RGB")
                arr = np.array(img).transpose(2, 0, 1)  # (3, H, W)
                lon_min, lat_min, lon_max, lat_max = tile_to_bounds(tx, ty, zoom)
                res_x = (lon_max - lon_min) / 256.0
                res_y = (lat_max - lat_min) / 256.0
                transform = from_origin(lon_min, lat_max, res_x, res_y)

                with rasterio.open(
                    str(out_tif),
                    "w",
                    driver="GTiff",
                    height=256,
                    width=256,
                    count=3,
                    dtype=rasterio.uint8,
                    crs="EPSG:4326",
                    transform=transform,
                ) as dst:
                    dst.write(arr)

                return {
                    "geotiff_path": str(out_tif),
                    "release_date": "2024-10-01",
                    "source": "live_satellite_tiles",
                    "lat": lat,
                    "lon": lon,
                }
            except Exception as e:
                logger.warning(f"Failed to write live GeoTIFF: {e}")

        # Fallback simulated GeoTIFF
        mock_path = self.cache_dir / f"simulated_{round(lat,4)}_{round(lon,4)}.tif"
        if not mock_path.exists():
            try:
                import rasterio
                from rasterio.transform import from_origin

                data = np.zeros((3, 256, 256), dtype=np.uint8)
                data[0] = 95   # Red
                data[1] = 140  # Green
                data[2] = 80   # Blue
                transform = from_origin(lon - 0.002, lat + 0.002, 0.000015, 0.000015)
                with rasterio.open(
                    str(mock_path),
                    "w",
                    driver="GTiff",
                    height=256,
                    width=256,
                    count=3,
                    dtype=rasterio.uint8,
                    crs="EPSG:4326",
                    transform=transform,
                ) as dst:
                    dst.write(data)
            except Exception as e:
                logger.warning(f"Could not write mock raster: {e}")

        return {
            "geotiff_path": str(mock_path),
            "release_date": "2024-04-01",
            "source": "simulated_cache",
            "lat": lat,
            "lon": lon,
        }

    def get_rgb_chip_for_bbox(
        self, field_bbox: Tuple[float, float, float, float], zoom: int = 19
    ) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """
        Extracts real RGB numpy chip (3, H, W) and GeoTIFF path covering a field parcel.
        """
        minx, miny, maxx, maxy = field_bbox
        cx = (minx + maxx) / 2.0
        cy = (miny + maxy) / 2.0

        # Check Karnal reference first
        if self.is_inside_karnal_reference(cy, cx) and settings.SAMPLE_TIFF_PATH.exists():
            try:
                import rasterio
                from rasterio.windows import from_bounds
                with rasterio.open(str(settings.SAMPLE_TIFF_PATH)) as src:
                    # Transform bounds to raster crs if needed
                    window = from_bounds(minx, miny, maxx, maxy, transform=src.transform)
                    chip = src.read([1, 2, 3], window=window)
                    if chip.shape[1] > 0 and chip.shape[2] > 0:
                        return chip, str(settings.SAMPLE_TIFF_PATH)
            except Exception as e:
                logger.debug(f"Karnal chip extraction fallback: {e}")

        # Live satellite tile
        tx, ty = latlon_to_tile(cy, cx, zoom)
        tile_bytes = self.fetch_live_tile(tx, ty, zoom)
        if tile_bytes:
            try:
                img = Image.open(io.BytesIO(tile_bytes)).convert("RGB")
                full_arr = np.array(img).transpose(2, 0, 1)  # (3, 256, 256)

                # Compute pixel bounding box inside this 256x256 tile
                lon_min, lat_min, lon_max, lat_max = tile_to_bounds(tx, ty, zoom)
                px_per_deg_x = 256.0 / max(1e-7, lon_max - lon_min)
                px_per_deg_y = 256.0 / max(1e-7, lat_max - lat_min)

                px0 = int(np.clip((minx - lon_min) * px_per_deg_x, 0, 255))
                px1 = int(np.clip((maxx - lon_min) * px_per_deg_x, 0, 255))
                py0 = int(np.clip((lat_max - maxy) * px_per_deg_y, 0, 255))
                py1 = int(np.clip((lat_max - miny) * px_per_deg_y, 0, 255))

                if px1 - px0 >= 4 and py1 - py0 >= 4:
                    chip = full_arr[:, py0:py1, px0:px1]
                else:
                    # Parcel is smaller than 4 pixels or near boundary; return center crop
                    mid_x = int(np.clip((cx - lon_min) * px_per_deg_x, 24, 232))
                    mid_y = int(np.clip((lat_max - cy) * px_per_deg_y, 24, 232))
                    chip = full_arr[:, mid_y - 20 : mid_y + 20, mid_x - 20 : mid_x + 20]

                out_tif = self.cache_dir / f"live_{zoom}_{tx}_{ty}.tif"
                return chip, str(out_tif)
            except Exception as e:
                logger.warning(f"Error parsing live tile chip: {e}")

        return None, None


imagery_service = ImageryService()
