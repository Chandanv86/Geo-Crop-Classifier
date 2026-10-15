"""
Tile mosaicking utility — stitches a grid of XYZ tiles (from
esri_wayback_client.fetch_aoi_tiles or similar) into a single georeferenced
GeoTIFF that segmentation_service can consume.
"""
from __future__ import annotations

import io
import math
from typing import List, Tuple

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from PIL import Image


def tile_bounds_lonlat(x: int, y: int, z: int) -> Tuple[float, float, float, float]:
    """Return (west, south, east, north) lon/lat bounds of a slippy-map tile."""
    n = 2.0 ** z
    west = x / n * 360.0 - 180.0
    east = (x + 1) / n * 360.0 - 180.0
    north = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    south = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 1) / n))))
    return west, south, east, north


def mosaic_tiles_to_geotiff(
    tiles: List[Tuple[int, int, bytes]], zoom: int, out_path: str, tile_size: int = 256
) -> str:
    """
    tiles: list of (x, y, png_or_jpeg_bytes) as returned by fetch_aoi_tiles.
    Writes a single 3-band uint8 GeoTIFF in EPSG:4326 covering the union of
    all tile bounds.
    """
    xs = sorted(set(t[0] for t in tiles))
    ys = sorted(set(t[1] for t in tiles))
    min_x, max_x = xs[0], xs[-1]
    min_y, max_y = ys[0], ys[-1]

    width = (max_x - min_x + 1) * tile_size
    height = (max_y - min_y + 1) * tile_size
    mosaic = np.zeros((height, width, 3), dtype=np.uint8)

    for x, y, data in tiles:
        img = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
        row = (y - min_y) * tile_size
        col = (x - min_x) * tile_size
        mosaic[row : row + tile_size, col : col + tile_size, :] = img

    west, _, _, north = tile_bounds_lonlat(min_x, min_y, zoom)
    _, south, east, _ = tile_bounds_lonlat(max_x, max_y, zoom)
    transform = from_bounds(west, south, east, north, width, height)

    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=3,
        dtype=mosaic.dtype,
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        for b in range(3):
            dst.write(mosaic[:, :, b], b + 1)

    return out_path
