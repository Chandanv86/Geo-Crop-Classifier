"""
Split geoBoundaries ADM3 (India Sub-Districts) into per-state GeoJSON files.

Since geoBoundaries ADM3 features only have shapeName/shapeID (no explicit
state/district hierarchy), we use centroid-based geographic grouping to
assign each tehsil to its state.

Input:  .cache/geoboundaries_adm3_simplified.geojson
Output: services/boundary_service/data/tehsils/{STATE_CODE}.geojson  (one file per state)
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / ".cache" / "geoboundaries_adm3_simplified.geojson"
OUTPUT_DIR = PROJECT_ROOT / "services" / "boundary_service" / "data" / "tehsils"
MANIFEST_PATH = OUTPUT_DIR / "_manifest.json"



import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from shapely.geometry import shape, Point

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / ".cache" / "geoboundaries_adm3_simplified.geojson"
STATES_FILE = PROJECT_ROOT / "services" / "boundary_service" / "data" / "admin1_india.geojson"
OUTPUT_DIR = PROJECT_ROOT / "services" / "boundary_service" / "data" / "tehsils"
MANIFEST_PATH = OUTPUT_DIR / "_manifest.json"

STATE_CODE_MAP = {
    "haryana": "HR", "punjab": "PB", "uttar-pradesh": "UP",
    "rajasthan": "RJ", "madhya-pradesh": "MP", "maharashtra": "MH",
    "gujarat": "GJ", "karnataka": "KA", "tamil-nadu": "TN",
    "kerala": "KL", "andhra-pradesh": "AP", "telangana": "TS",
    "west-bengal": "WB", "bihar": "BR", "jharkhand": "JH",
    "odisha": "OR", "chhattisgarh": "CG", "assam": "AS",
    "uttarakhand": "UK", "himachal-pradesh": "HP",
    "jammu-and-kashmir": "JK", "goa": "GA", "delhi": "DL",
    "chandigarh": "CH", "sikkim": "SK", "tripura": "TR",
    "meghalaya": "ML", "mizoram": "MZ", "manipur": "MN",
    "nagaland": "NL", "arunachal-pradesh": "AR",
    "ladakh": "LA", "puducherry": "PY", "lakshadweep": "LD",
    "andaman-and-nicobar": "AN", "dadra-and-nagar-haveli": "DN",
    "daman-and-diu": "DD",
}

def load_state_polygons():
    with open(STATES_FILE, "r", encoding="utf-8") as f:
        states_data = json.load(f)
    polys = []
    for f in states_data.get("features", []):
        props = f.get("properties", {})
        code = props.get("state_code") or props.get("iso3166-2") or props.get("state_id")
        name = props.get("name") or props.get("NAME_1")
        if not code and name:
            slug = re.sub(r"[^a-z0-9]+", "-", name.lower().strip()).strip("-")
            code = STATE_CODE_MAP.get(slug)
        if code:
            code = code.replace("IN-", "")
            polys.append((code, shape(f.get("geometry"))))
    return polys

state_polys = load_state_polygons()

def centroid_from_geometry(geom):
    """Compute approximate centroid from geometry using Shapely."""
    try:
        c = shape(geom).centroid
        return c.x, c.y
    except Exception:
        return None, None

def classify_state(lon, lat):
    """Map a lon/lat centroid to Indian state code using true intersection."""
    pt = Point(lon, lat)
    for code, poly in state_polys:
        if poly.contains(pt):
            return code
    # Fallback to closest state if point is slightly outside
    closest_code = "XX"
    min_dist = float('inf')
    for code, poly in state_polys:
        dist = poly.distance(pt)
        if dist < min_dist:
            min_dist = dist
            closest_code = code
    return closest_code


def slugify(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower().strip()).strip("-")


def main():
    if not INPUT_FILE.exists():
        print(f"ERROR: Input file not found: {INPUT_FILE}")
        print("Run download_adm3.py first.")
        sys.exit(1)

    print(f"Reading {INPUT_FILE} ...")
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    features = data.get("features", [])
    print(f"Total features: {len(features)}")

    # Group by state
    state_groups = defaultdict(list)
    unclassified = 0

    for feat in features:
        props = feat.get("properties", {})
        geom = feat.get("geometry", {})
        cx, cy = centroid_from_geometry(geom)

        if cx is None:
            unclassified += 1
            continue

        state_code = classify_state(cx, cy)
        
        shape_name = props.get("shapeName", "Unknown")
        shape_id = props.get("shapeID", "")
        
        tehsil_code = f"TEH_{slugify(shape_name).upper().replace('-', '_')}"

        enriched = {
            "type": "Feature",
            "id": tehsil_code,
            "properties": {
                "tehsil_code": tehsil_code,
                "tehsil_name": shape_name,
                "state_code": state_code,
                "shape_id": shape_id,
            },
            "geometry": geom,
        }
        state_groups[state_code].append(enriched)

    # Write per-state files
    manifest = {}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    for state_code in sorted(state_groups.keys()):
        feats = state_groups[state_code]
        out_file = OUTPUT_DIR / f"{state_code}.geojson"
        
        collection = {
            "type": "FeatureCollection",
            "name": f"Tehsils_{state_code}",
            "features": feats,
        }
        
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(collection, f, ensure_ascii=False)
        
        manifest[state_code] = {
            "state_code": state_code,
            "count": len(feats),
            "file": f"{state_code}.geojson",
        }
        
        print(f"  {state_code}: {len(feats)} tehsils -> {out_file.name}")

    # Write manifest
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    total = sum(len(v) for v in state_groups.values())
    print(f"\nSplit complete!")
    print(f"  States: {len(state_groups)}")
    print(f"  Total tehsils written: {total}")
    print(f"  Unclassified (no geometry): {unclassified}")
    print(f"  Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
