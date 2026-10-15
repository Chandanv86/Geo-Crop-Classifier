"""
Harvest Real Agricultural Tiles from ESRI Wayback & Local Rasters

Downloads high-resolution (Zoom 19, ~0.30m/px) satellite/aerial imagery
tiles across representative Indian agricultural districts for real-world
model training:
  1. Karnal, Haryana (Rice, Wheat, Bare Soil)
  2. Sirsa, Haryana (Cotton, Mustard, Bare Soil)
  3. Muzaffarnagar, Uttar Pradesh (Sugarcane, Bare Soil)
  4. Bathinda, Punjab (Cotton, Wheat, Bare Soil)
  5. Alwar, Rajasthan (Mustard, Bare Soil)
"""
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import math
import io
from typing import List, Tuple

import httpx
import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import from_bounds

# Ensure rasterio uses its internal verified proj.db
_proj_dir = os.path.join(os.path.dirname(rasterio.__file__), "proj_data")
os.environ["PROJ_DATA"] = _proj_dir
os.environ["PROJ_LIB"] = _proj_dir

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "ml_training", "reference_data", "real_tiles")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Representative agricultural coordinates (Lat, Lon, District, Optimal Zoom Level, Primary Crops / Soil)
AGRICULTURAL_SITES = [
    {
        "id": "haryana_karnal_01",
        "district": "Karnal",
        "state": "Haryana",
        "lat": 29.6685,
        "lon": 76.9645,
        "zoom": 19,
        "primary_classes": ["bare_soil", "wheat", "rice"],
        "desc": "Karnal northern farmland parcel"
    },
    {
        "id": "haryana_karnal_02",
        "district": "Karnal",
        "state": "Haryana",
        "lat": 29.6740,
        "lon": 76.9720,
        "zoom": 19,
        "primary_classes": ["bare_soil", "wheat", "rice"],
        "desc": "Karnal canal-irrigated farmland"
    },
    {
        "id": "haryana_sirsa_cotton",
        "district": "Sirsa",
        "state": "Haryana",
        "lat": 29.5350,
        "lon": 75.0280,
        "zoom": 18,
        "primary_classes": ["cotton", "mustard", "bare_soil"],
        "desc": "Sirsa major cotton belt field parcel"
    },
    {
        "id": "punjab_bathinda_cotton",
        "district": "Bathinda",
        "state": "Punjab",
        "lat": 30.2110,
        "lon": 74.9455,
        "zoom": 18,
        "primary_classes": ["cotton", "wheat", "bare_soil"],
        "desc": "Bathinda Malwa cotton belt parcel"
    },
    {
        "id": "up_muzaffarnagar_sugarcane",
        "district": "Muzaffarnagar",
        "state": "Uttar Pradesh",
        "lat": 29.4727,
        "lon": 77.7085,
        "zoom": 18,
        "primary_classes": ["sugarcane", "wheat", "bare_soil"],
        "desc": "Muzaffarnagar prime sugarcane farmland"
    },
    {
        "id": "rajasthan_alwar_mustard",
        "district": "Alwar",
        "state": "Rajasthan",
        "lat": 27.5530,
        "lon": 76.6346,
        "zoom": 19,
        "primary_classes": ["mustard", "wheat", "bare_soil"],
        "desc": "Alwar oilseed/mustard agricultural basin"
    }
]

TILE_URL_TEMPLATE = (
    "https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/"
    "WMTS/1.0.0/default028mm/MapServer/tile/{release}/{z}/{y}/{x}"
)


def latlon_to_tile(lat: float, lon: float, zoom: int) -> Tuple[int, int]:
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.log(math.tan(lat_rad) + 1 / math.cos(lat_rad)) / math.pi) / 2.0 * n)
    return x, y


def tile_bounds_lonlat(x: int, y: int, z: int) -> Tuple[float, float, float, float]:
    n = 2.0 ** z
    west = x / n * 360.0 - 180.0
    east = (x + 1) / n * 360.0 - 180.0
    north = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    south = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 1) / n))))
    return west, south, east, north


def fetch_tile_with_fallback(client: httpx.Client, z: int, x: int, y: int) -> bytes:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    # Primary: Standard ArcGIS World Imagery MapServer (high reliability)
    standard_url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
    try:
        resp = client.get(standard_url, timeout=12, headers=headers)
        if resp.status_code == 200 and len(resp.content) > 1500:
            return resp.content
    except Exception:
        pass

    # Secondary: Wayback releases
    releases = [47444, 45124, 30000, 1]
    for release in releases:
        url = TILE_URL_TEMPLATE.format(release=release, z=z, y=y, x=x)
        try:
            resp = client.get(url, timeout=10, headers=headers)
            if resp.status_code == 200 and len(resp.content) > 1500:
                return resp.content
        except Exception:
            continue

    raise RuntimeError(f"Could not fetch non-empty tile z={z}, x={x}, y={y}")


def download_aoi_geotiff(site: dict, zoom: int = 19, tile_radius: int = 1) -> str:
    out_path = os.path.join(OUTPUT_DIR, f"{site['id']}_z{zoom}.tif")
    if os.path.exists(out_path):
        try:
            with rasterio.open(out_path) as chk:
                arr = chk.read()
                mean_chk = float(np.mean(arr))
                std_chk = float(np.std(arr))
                if mean_chk > 20.0 and std_chk > 10.0:
                    print(f"  [CACHE VALID] {site['id']} (Mean={mean_chk:.1f}, Std={std_chk:.1f})")
                    return out_path
        except Exception:
            pass
        # Corrupted / black tile cleanup
        try:
            os.remove(out_path)
            print(f"  [CLEANUP] Deleted empty/corrupted tile: {out_path}")
        except Exception:
            pass

    cx, cy = latlon_to_tile(site["lat"], site["lon"], zoom)
    tiles = []
    print(f"  Downloading {site['id']} ({site['district']}, {site['state']}) grid at Zoom {zoom}...")

    with httpx.Client() as client:
        for dx in range(-tile_radius, tile_radius + 1):
            for dy in range(-tile_radius, tile_radius + 1):
                x, y = cx + dx, cy + dy
                try:
                    data = fetch_tile_with_fallback(client, zoom, x, y)
                    tiles.append((x, y, data))
                except Exception as e:
                    print(f"    Warning: tile ({x}, {y}) failed: {e}")

    if not tiles or len(tiles) < ((2 * tile_radius + 1) ** 2):
        print(f"  Failed to fetch complete grid for {site['id']}")
        return ""

    tile_size = 256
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

    # Strict Quality Check: Ensure tile is NOT black / blank
    mean_val = float(np.mean(mosaic))
    std_val = float(np.std(mosaic))
    black_pct = float(np.mean(mosaic < 15) * 100)
    print(f"    Tile stats: Mean={mean_val:.1f}, Std={std_val:.1f}, Black%={black_pct:.1f}%")
    if mean_val < 20.0 or std_val < 10.0 or black_pct > 25.0:
        raise ValueError(f"REJECTED: Tile {site['id']} is black/blank! Mean={mean_val:.1f}")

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
        dtype="uint8",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        for b in range(3):
            dst.write(mosaic[:, :, b], b + 1)

    print(f"  [SUCCESS] Saved verified high-res tile: {out_path} ({width}x{height} px)")
    return out_path


def main():
    print(f"\n{'='*75}\n🛰️  HARVESTING REAL AGRICULTURAL TILES (INDIA)\n{'='*75}")
    harvested = []
    for site in AGRICULTURAL_SITES:
        try:
            zoom_lvl = site.get("zoom", 19)
            path = download_aoi_geotiff(site, zoom=zoom_lvl, tile_radius=1)
            if path:
                harvested.append({"site": site, "path": path})
        except Exception as e:
            print(f"  Error on {site['id']}: {e}")

    print(f"\nTotal real imagery rasters available: {len(harvested)}")
    print(f"Tiles stored in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
