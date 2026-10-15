import sys, os, math, io
sys.path.insert(0, os.path.abspath("."))
import pyproj
os.environ["PROJ_DATA"] = pyproj.datadir.get_data_dir()
os.environ["PROJ_LIB"] = pyproj.datadir.get_data_dir()

import httpx
from PIL import Image
import numpy as np
import rasterio
from rasterio.transform import from_origin
from catboost import CatBoostClassifier
from backend.services.catboost_service import compute_physical_features
from services.segmentation_service.classical_cv_runner import segment_field_classical

def latlon_to_tile(lat, lon, zoom):
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n)
    return x, y

def tile_to_bounds(x, y, z):
    n = 2.0 ** z
    lon_min = x / n * 360.0 - 180.0
    lat_rad_max = math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n)))
    lat_max = math.degrees(lat_rad_max)
    lon_max = (x + 1.0) / n * 360.0 - 180.0
    lat_rad_min = math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y + 1.0) / n)))
    lat_min = math.degrees(lat_rad_min)
    return lon_min, lat_min, lon_max, lat_max

# Test coordinate in Hasanganj, UP
lat, lon = 26.805, 80.505
zoom = 19
tx, ty = latlon_to_tile(lat, lon, zoom)
lon_min, lat_min, lon_max, lat_max = tile_to_bounds(tx, ty, zoom)

print(f"Fetching real tile for Hasanganj ({lat}, {lon}) -> tile ({tx}, {ty}, {zoom})")
r = httpx.get(f"https://mt1.google.com/vt/lyrs=s&x={tx}&y={ty}&z={zoom}", timeout=10)
img = Image.open(io.BytesIO(r.content)).convert("RGB")
arr = np.array(img).transpose(2, 0, 1)

# Write to test GeoTIFF
out_tif = "tests/hasanganj_sample.tif"
res_x = (lon_max - lon_min) / 256.0
res_y = (lat_max - lat_min) / 256.0
transform = from_origin(lon_min, lat_max, res_x, res_y)

with rasterio.open(
    out_tif, "w",
    driver="GTiff",
    height=256,
    width=256,
    count=3,
    dtype=rasterio.uint8,
    crs="EPSG:4326",
    transform=transform,
) as dst:
    dst.write(arr)

print(f"Saved real GeoTIFF to {out_tif}")

# Test real field segmentation with classical CV on this real satellite image
seg_result = segment_field_classical(out_tif, lat, lon)
print("Segmented polygon with CV on real satellite image! Superpixels merged:", seg_result.superpixel_count_merged)

# Test real physical features & CatBoost inference
feats = compute_physical_features(arr)
print("Computed 24 features on real satellite pixels:")
print("  VARI Mean:", round(feats['vari_mean'], 4))
print("  Soil Color Index:", round(feats['soil_color_index'], 4))
print("  Texture Roughness:", round(feats['texture_roughness'], 4))

m = CatBoostClassifier()
m.load_model("models/catboost/best_model.cbm")
with open("models/catboost/real_feature_names.json") as f:
    import json
    fnames = json.load(f)

vec = np.array([[feats[fn] for fn in fnames]], dtype=np.float32)
probs = m.predict_proba(vec)[0]
best_idx = np.argmax(probs)
print(f"CatBoost Prediction on real Hasanganj field: {m.classes_[best_idx]} ({round(probs[best_idx]*100, 1)}%)")
