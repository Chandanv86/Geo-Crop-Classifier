"""
Turn AgriFieldNet train label chips into one polygon per field (WGS84) with its crop label.

Input  (downloaded from s3://radiantearth/agrifieldnet-competition, CC-BY-4.0):
  <root>/train_labels/ref_agrifieldnet_competition_v1_labels_train_{chip}.tif           crop code per pixel
  <root>/train_labels/ref_agrifieldnet_competition_v1_labels_train_{chip}_field_ids.tif field id per pixel
Output:
  <root>/agrifieldnet_fields.parquet   (GeoParquet: field_id, crop_code, crop, n_pixels, area_ha, chips, geometry)

A field can span several chips: pixels are merged by field_id. Fields whose pixels carry more than
one crop code are dropped (label conflict). Test-set fields have no crop label and are not used.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape
from shapely.ops import unary_union

CROPS = {1: "wheat", 2: "mustard", 3: "lentil", 4: "fallow", 5: "green_pea", 6: "sugarcane", 8: "garlic",
         9: "maize", 13: "gram", 14: "coriander", 15: "potato", 16: "berseem", 36: "rice"}


def main(root: str) -> int:
    root = Path(root)
    lab_dir = root / "train_labels"
    parts = defaultdict(list)          # field_id -> [(geom, crs, crop_code, npix, chip)]
    for lab in sorted(lab_dir.glob("*_train_*.tif")):
        if lab.name.endswith("_field_ids.tif"):
            continue
        chip = lab.stem.rsplit("_", 1)[-1]
        fid_path = lab.with_name(lab.stem + "_field_ids.tif")
        with rasterio.open(lab) as rl, rasterio.open(fid_path) as rf:
            crop = rl.read(1)
            fid = rf.read(1).astype(np.int32)
            transform, crs = rf.transform, rf.crs
        mask = fid > 0
        if not mask.any():
            continue
        for geom, val in shapes(fid, mask=mask, transform=transform):
            f = int(val)
            g = shape(geom)
            codes = crop[fid == f]
            parts[f].append((g, crs, codes, chip))

    rows = []
    dropped_conflict = 0
    for f, items in parts.items():
        codes = np.concatenate([c for _, _, c, _ in items])
        codes = codes[codes > 0]
        uniq = np.unique(codes)
        if len(uniq) != 1 or int(uniq[0]) not in CROPS:
            dropped_conflict += 1
            continue
        # reproject each part to WGS84, then merge (chips can be in different UTM zones)
        geoms = [gpd.GeoSeries([g], crs=crs).to_crs(4326).iloc[0] for g, crs, _, _ in items]
        g = unary_union(geoms)
        utm = gpd.GeoSeries([g], crs=4326).estimate_utm_crs()
        area_ha = float(gpd.GeoSeries([g], crs=4326).to_crs(utm).area.iloc[0] / 1e4)
        rows.append({"field_id": f, "crop_code": int(uniq[0]), "crop": CROPS[int(uniq[0])],
                     "n_pixels": int(len(codes)), "area_ha": round(area_ha, 4),
                     "chips": ",".join(sorted({c for _, _, _, c in items})), "geometry": g})
    gdf = gpd.GeoDataFrame(rows, crs=4326)
    out = root / "agrifieldnet_fields.parquet"
    gdf.to_parquet(out)
    print(f"fields: {len(gdf)} (dropped {dropped_conflict} with conflicting/unknown labels) -> {out}")
    print(gdf["crop"].value_counts().to_string())
    print("pixels per field: median", int(gdf.n_pixels.median()), "| area ha median", round(gdf.area_ha.median(), 3))
    print("bounds:", [round(v, 3) for v in gdf.total_bounds])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "external_data/agrifieldnet"))
