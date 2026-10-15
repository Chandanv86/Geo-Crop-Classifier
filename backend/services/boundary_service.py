"""
Boundary Service — Full Deep Hierarchy:
  State -> District -> Tehsil (ADM3) -> Village (ADM4+)

Data sources:
  - States: admin1_india.geojson (static, 36 states/UTs)
  - Districts: india_districts/{state_slug}.geojson (static, ~780 districts)
  - Tehsils: tehsils/{STATE_CODE}.geojson (static, 6,822 sub-districts from geoBoundaries)
  - Villages: Overpass API (on-demand) + local cache + pilot data fallback
"""
from __future__ import annotations

import json
import logging
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import settings

logger = logging.getLogger("boundary_service")


# ── Built-in sample states (used only when no file found) ──
SAMPLE_STATES_GEOJSON: Dict[str, Any] = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "id": "HR",
            "properties": {"state_code": "HR", "state_name": "Haryana", "capital": "Chandigarh"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[74.46,29.58],[76.84,30.55],[77.36,29.98],[77.40,28.10],[76.28,27.80],[75.20,28.60],[74.46,29.58]]],
            },
        },
    ],
}

# ── Built-in districts for Haryana ──
SAMPLE_DISTRICTS_HR: Dict[str, Any] = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "id": "KARNAL",
            "properties": {"district_code": "KARNAL", "district_name": "Karnal", "state_code": "HR"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[76.70,29.60],[77.15,29.85],[77.18,29.50],[76.85,29.40],[76.70,29.60]]],
            },
        },
    ],
}


class BoundaryService:
    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir or settings.DATA_DIR
        self._tehsil_cache: Dict[str, Dict[str, Any]] = {}

    def _read_file_or_none(self, path: Path) -> Optional[Dict[str, Any]]:
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error reading GeoJSON {path}: {e}")
        return None

    # ─── States ───────────────────────────────────────────────────
    def get_states(self) -> Dict[str, Any]:
        for candidate in ["admin1_india.geojson", "states_simplified.geojson"]:
            data = self._read_file_or_none(self.data_dir / candidate)
            if data:
                return data
        return SAMPLE_STATES_GEOJSON

    # ─── Districts ────────────────────────────────────────────────
    def get_districts(self, state_code: str) -> Dict[str, Any]:
        code = state_code.strip()
        slug = code.lower().replace(" ", "-")
        candidates = [
            self.data_dir / "india_districts" / f"{slug}.geojson",
            self.data_dir / "districts" / f"{code}.geojson",
            self.data_dir / "districts" / f"{code.upper()}.geojson",
        ]
        for p in candidates:
            data = self._read_file_or_none(p)
            if data:
                return data

        if code.upper() == "HR":
            return SAMPLE_DISTRICTS_HR

        logger.info(f"Using fallback district data for state {code}")
        return {"type": "FeatureCollection", "features": []}

    # ─── Tehsils (Sub-Districts) ─────────────────────────────────
    def _load_state_tehsils(self, state_code: str) -> Dict[str, Any]:
        """Load all tehsils for a state from the per-state geojson file."""
        sc = state_code.upper()
        if sc in self._tehsil_cache:
            return self._tehsil_cache[sc]

        tehsils_dir = self.data_dir / "tehsils"
        # Try per-state file first (from geoBoundaries split)
        candidate = tehsils_dir / f"{sc}.geojson"
        data = self._read_file_or_none(candidate)
        if data:
            self._tehsil_cache[sc] = data
            logger.info(f"Loaded {len(data.get('features', []))} tehsils for state {sc}")
            return data

        # Try state subfolder approach (e.g. tehsils/HR/KARNAL.geojson)
        state_dir = tehsils_dir / sc
        if state_dir.exists() and state_dir.is_dir():
            all_features: List[Dict[str, Any]] = []
            for f in sorted(state_dir.glob("*.geojson")):
                d = self._read_file_or_none(f)
                if d and "features" in d:
                    all_features.extend(d["features"])
            if all_features:
                result = {"type": "FeatureCollection", "features": all_features}
                self._tehsil_cache[sc] = result
                return result

        return {"type": "FeatureCollection", "features": []}

    def get_tehsils(self, district_code: str, state_code: str = None) -> Dict[str, Any]:
        """
        Return tehsils that fall within (or are associated with) a given district.
        Strategy: load all tehsils for the state, then filter by bbox overlap.
        """
        dc = district_code.upper()

        # If state_code is provided, use it directly; otherwise try to resolve
        if not state_code:
            # Try to determine state from district code patterns
            state_code = self._resolve_state_from_district(dc)

        if not state_code:
            logger.warning(f"Cannot resolve state for district {dc}")
            return {"type": "FeatureCollection", "features": []}

        all_tehsils = self._load_state_tehsils(state_code)
        if not all_tehsils.get("features"):
            return all_tehsils

        # Get the district geometry to filter tehsils spatially
        districts = self.get_districts(state_code)
        district_bbox = None
        for feat in districts.get("features", []):
            props = feat.get("properties", {})
            d_code = (props.get("district_code", "") or 
                      props.get("NAME_2", "") or 
                      props.get("name", "")).upper().replace(" ", "_")
            if d_code == dc or dc in d_code or d_code in dc:
                district_bbox = self._compute_bbox(feat.get("geometry", {}))
                break

        if not district_bbox:
            # Return all tehsils for the state if can't filter
            return all_tehsils

        # Extract district polygon for exact spatial filtering
        try:
            from shapely.geometry import shape, Point
            import shapely.prepared
            district_poly = None
            for feat in districts.get("features", []):
                props = feat.get("properties", {})
                d_code = (props.get("district_code", "") or 
                          props.get("NAME_2", "") or 
                          props.get("name", "")).upper().replace(" ", "_")
                if d_code == dc or dc in d_code or d_code in dc:
                    district_poly = shape(feat.get("geometry", {}))
                    break
            
            if not district_poly:
                return all_tehsils
                
            prep_poly = shapely.prepared.prep(district_poly)
            
            filtered = []
            for feat in all_tehsils.get("features", []):
                geom = feat.get("geometry", {})
                cx, cy = self._centroid(geom)
                if cx is not None:
                    # Check if tehsil centroid falls within the exact district polygon
                    if prep_poly.contains(Point(cx, cy)):
                        filtered.append(feat)
                        continue
                        
                # Fallback to bbox check if centroid failed or point is slightly outside
                minx, miny, maxx, maxy = district_bbox
                if cx is not None and (minx - 0.05) <= cx <= (maxx + 0.05) and (miny - 0.05) <= cy <= (maxy + 0.05):
                    # Do full intersection check as fallback
                    try:
                        t_poly = shape(geom)
                        if prep_poly.intersects(t_poly) and prep_poly.intersection(t_poly).area > (t_poly.area * 0.1):
                            filtered.append(feat)
                    except Exception:
                        pass
                        
            if filtered:
                return {"type": "FeatureCollection", "features": filtered}
        except ImportError:
            # Fallback to naive bbox if shapely is missing
            padding = 0.15
            minx, miny, maxx, maxy = district_bbox
            filtered = []
            for feat in all_tehsils.get("features", []):
                cx, cy = self._centroid(feat.get("geometry", {}))
                if cx is not None and (minx - padding) <= cx <= (maxx + padding) and (miny - padding) <= cy <= (maxy + padding):
                    filtered.append(feat)
            if filtered:
                return {"type": "FeatureCollection", "features": filtered}

        # Fallback: return all state tehsils
        return all_tehsils

    # ─── Villages ─────────────────────────────────────────────────
    def get_villages(self, district_code: str = None, tehsil_code: str = None,
                     bbox: Optional[str] = None) -> Dict[str, Any]:
        """
        Returns village boundaries for a given tehsil or district.
        Search order:
          1. Local cached files: data/villages/{state}/{district}/{tehsil}.geojson
          2. Pilot data in data/villages/ directory
          3. Overpass API on-demand fetch (if httpx available)
          4. Synthetic fallback
        """
        # 1. Try local cached tehsil village files
        if tehsil_code:
            teh_code = tehsil_code.upper()
            villages_dir = self.data_dir / "villages"
            if villages_dir.exists():
                for state_dir in villages_dir.iterdir():
                    if state_dir.is_dir():
                        for dist_dir in state_dir.iterdir():
                            if dist_dir.is_dir():
                                candidate = dist_dir / f"{teh_code}.geojson"
                                data = self._read_file_or_none(candidate)
                                if data:
                                    logger.info(f"Loaded villages for tehsil {teh_code}")
                                    return data

        # 2. Try loading all villages for a district
        if district_code:
            code = district_code.upper()
            villages_dir = self.data_dir / "villages"
            if villages_dir.exists():
                all_features: List[Dict[str, Any]] = []
                for state_dir in villages_dir.iterdir():
                    if state_dir.is_dir():
                        dist_dir = state_dir / code
                        if dist_dir.exists() and dist_dir.is_dir():
                            for village_file in sorted(dist_dir.glob("*.geojson")):
                                data = self._read_file_or_none(village_file)
                                if data and "features" in data:
                                    all_features.extend(data["features"])
                if all_features:
                    return {"type": "FeatureCollection", "features": all_features}

        # 3. Try Overpass API with short timeout
        if bbox:
            cached = self._try_overpass_villages(bbox)
            if cached and cached.get("features") and len(cached["features"]) >= 3:
                return cached

        # 4. No Villages Found - Return Strict Error (No Fake Data)
        return {
            "type": "FeatureCollection",
            "features": [],
            "metadata": {
                "error": "No authentic village boundary data found for this Tehsil."
            }
        }

    def _try_overpass_villages(self, bbox_str: str) -> Optional[Dict[str, Any]]:
        """
        Fetch village/settlement boundaries from OpenStreetMap Overpass API.
        Results are cached to disk.
        """
        try:
            parts = [float(x) for x in bbox_str.split(",")]
            if len(parts) != 4:
                return None
            minx, miny, maxx, maxy = parts
        except (ValueError, TypeError):
            return None

        # Check cache first
        cache_key = hashlib.md5(bbox_str.encode()).hexdigest()[:12]
        cache_dir = self.data_dir / "villages" / "_overpass_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{cache_key}.geojson"

        cached = self._read_file_or_none(cache_file)
        if cached and cached.get("features"):
            logger.info(f"Returning cached Overpass villages for bbox {bbox_str}")
            return cached

        # Query Overpass API
        # admin_level=9 or 10 for villages in India
        overpass_query = f"""
        [out:json][timeout:15];
        (
          relation["admin_level"~"9|10"]({miny},{minx},{maxy},{maxx});
          way["admin_level"~"9|10"]({miny},{minx},{maxy},{maxx});
          relation["place"~"village"]({miny},{minx},{maxy},{maxx});
        );
        out body;
        >;
        out skel qt;
        """

        try:
            import httpx
            logger.info(f"Querying Overpass API for villages in bbox {bbox_str}")
            headers = {
                "User-Agent": "WorldCerealIndiaPlatform/1.0 (contact@worldcereal.test)",
                "Content-Type": "application/x-www-form-urlencoded"
            }
            resp = httpx.post(
                "https://overpass-api.de/api/interpreter",
                data={"data": overpass_query},
                headers=headers,
                timeout=10.0,
            )
            if resp.status_code == 200:
                osm_data = resp.json()
                geojson = self._overpass_to_geojson(osm_data, minx, miny, maxx, maxy)
                if geojson.get("features"):
                    # Cache to disk
                    with open(cache_file, "w", encoding="utf-8") as f:
                        json.dump(geojson, f, ensure_ascii=False)
                    logger.info(f"Cached {len(geojson['features'])} villages from Overpass")
                    return geojson
        except ImportError:
            logger.debug("httpx not available, skipping Overpass API")
        except Exception as e:
            logger.warning(f"Overpass API query failed: {e}")

        return None

    def _overpass_to_geojson(self, osm_data: dict, minx, miny, maxx, maxy) -> Dict[str, Any]:
        """Convert Overpass JSON response to GeoJSON FeatureCollection."""
        features = []
        elements = osm_data.get("elements", [])

        # Index nodes for way resolution
        nodes = {}
        for el in elements:
            if el.get("type") == "node":
                nodes[el["id"]] = (el.get("lon", 0), el.get("lat", 0))

        idx = 1
        for el in elements:
            tags = el.get("tags", {})
            name = tags.get("name", tags.get("name:en", f"Settlement_{idx}"))

            if el["type"] == "node" and "place" in tags:
                # Point settlement -> create a small buffer polygon
                lon, lat = el.get("lon", 0), el.get("lat", 0)
                d = 0.008  # ~800m radius
                features.append({
                    "type": "Feature",
                    "id": f"VIL_OSM_{el['id']}",
                    "properties": {
                        "village_code": f"VIL_OSM_{el['id']}",
                        "village_name": name,
                        "source": "osm_overpass",
                        "osm_id": el["id"],
                    },
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[lon-d,lat-d],[lon+d,lat-d],[lon+d,lat+d],[lon-d,lat+d],[lon-d,lat-d]]],
                    },
                })
                idx += 1

            elif el["type"] == "way" and el.get("nodes"):
                # Closed way -> polygon
                coords = [list(nodes.get(nid, (0, 0))) for nid in el["nodes"] if nid in nodes]
                if len(coords) >= 4:
                    if coords[0] != coords[-1]:
                        coords.append(coords[0])
                    features.append({
                        "type": "Feature",
                        "id": f"VIL_OSM_{el['id']}",
                        "properties": {
                            "village_code": f"VIL_OSM_{el['id']}",
                            "village_name": name,
                            "source": "osm_overpass",
                            "osm_id": el["id"],
                        },
                        "geometry": {"type": "Polygon", "coordinates": [coords]},
                    })
                    idx += 1

        return {"type": "FeatureCollection", "features": features}

    # ─── Helper Methods ───────────────────────────────────────────
    def _compute_bbox(self, geometry: dict):
        """Compute [minx, miny, maxx, maxy] from a GeoJSON geometry."""
        pts = []
        def walk(c):
            if isinstance(c, list) and len(c) >= 2 and isinstance(c[0], (int, float)):
                pts.append((c[0], c[1]))
            elif isinstance(c, list):
                for sub in c:
                    walk(sub)
        walk(geometry.get("coordinates", []))
        if not pts:
            return None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (min(xs), min(ys), max(xs), max(ys))

    def _centroid(self, geometry: dict):
        """Compute approximate centroid of a geometry."""
        pts = []
        def walk(c):
            if isinstance(c, list) and len(c) >= 2 and isinstance(c[0], (int, float)):
                pts.append((c[0], c[1]))
            elif isinstance(c, list):
                for sub in c:
                    walk(sub)
        walk(geometry.get("coordinates", []))
        if not pts:
            return None, None
        return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)

    def _resolve_state_from_district(self, district_code: str) -> Optional[str]:
        """Try to resolve state code from district code by scanning district files."""
        districts_dir = self.data_dir / "india_districts"
        if not districts_dir.exists():
            return None
        dc = district_code.upper()
        for f in districts_dir.glob("*.geojson"):
            if f.name.startswith("_"):
                continue
            data = self._read_file_or_none(f)
            if not data:
                continue
            for feat in data.get("features", []):
                props = feat.get("properties", {})
                name = (props.get("NAME_2", "") or props.get("name", "")).upper().replace(" ", "_")
                if dc == name or dc in name:
                    # Extract state from filename/manifest
                    state_slug = f.stem
                    # Map slug -> state code
                    slug_to_code = {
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
                    return slug_to_code.get(state_slug)
        return None


boundary_service = BoundaryService()
