"""
Boundary Service — India -> State -> District -> Tehsil -> Village

Data (built by scripts/build_india_boundaries.py from ONE source, geoBoundaries gbOpen IND):
  - States:    admin1_india.geojson            (36; each state = union of its districts)
  - Districts: india_districts/{slug}.geojson  (734, 2021 LGD-based; _manifest.json maps slug <-> state_code)
  - Tehsils:   tehsils/{STATE_CODE}.geojson    (6,816, 2018; each lists the districts it overlaps)

Villages — India has ~6.4 lakh villages and no open, nationwide village-polygon layer in this
repo, so villages are resolved in this order:
  1. Official polygons, if you add them: villages/official/{STATE_CODE}.geojson
     (e.g. Census-2011 village polygons from SHRUG / Bhuvan / state land-records portals).
  2. OpenStreetMap admin boundaries (admin_level 9/10) inside the tehsil, when they exist.
  3. Otherwise APPROXIMATE village areas: Voronoi cells around OpenStreetMap village/town
     points, clipped to the tehsil (each piece of land is assigned to its nearest village).
     These are flagged boundary_type="approximate_voronoi" — they are NOT legal boundaries.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.config import settings

logger = logging.getLogger("boundary_service")

OVERPASS_URLS = [u.strip() for u in os.getenv(
    "OVERPASS_URLS",
    "https://overpass-api.de/api/interpreter,"
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter,"
    "https://overpass.kumi.systems/api/interpreter",
).split(",") if u.strip()]
OVERPASS_TIMEOUT_S = float(os.getenv("OVERPASS_TIMEOUT_S", "60"))
MIN_SECONDARY_TEHSIL_FRAC = 0.25  # a tehsil is listed under a non-primary district only if >=25% of it lies there

APPROX_NOTE = ("Approximate village areas: each cell is the land closer to that OpenStreetMap village point "
               "than to any other (Voronoi), clipped to the tehsil. Not legal/cadastral boundaries.")


def _empty(error: Optional[str] = None, **meta) -> Dict[str, Any]:
    md = dict(meta)
    if error:
        md["error"] = error
    return {"type": "FeatureCollection", "features": [], "metadata": md}


def _norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", (s or "").upper()).strip("_")


class BoundaryService:
    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = Path(data_dir or settings.DATA_DIR)
        self._cache: Dict[str, Any] = {}

    # ─── file helpers ─────────────────────────────────────────────
    def _read(self, path: Path) -> Optional[Dict[str, Any]]:
        key = str(path)
        if key in self._cache:
            return self._cache[key]
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:  # noqa: BLE001
            logger.error("Error reading %s: %s", path, e)
            return None
        self._cache[key] = data
        return data

    def _district_manifest(self) -> Dict[str, Any]:
        return self._read(self.data_dir / "india_districts" / "_manifest.json") or {}

    def _slug_for_state(self, state: str) -> Optional[str]:
        s = (state or "").strip()
        manifest = self._district_manifest()
        if s.lower() in manifest:
            return s.lower()
        for slug, info in manifest.items():
            if info.get("state_code", "").upper() == s.upper() or _norm(info.get("name", "")) == _norm(s):
                return slug
        return None

    def _code_for_slug(self, slug: str) -> Optional[str]:
        return (self._district_manifest().get(slug) or {}).get("state_code")

    # ─── States ───────────────────────────────────────────────────
    def get_states(self) -> Dict[str, Any]:
        return self._read(self.data_dir / "admin1_india.geojson") or _empty("admin1_india.geojson missing")

    # ─── Districts ────────────────────────────────────────────────
    def get_districts(self, state_code: str) -> Dict[str, Any]:
        slug = self._slug_for_state(state_code)
        if not slug:
            return _empty(f"Unknown state '{state_code}'")
        return self._read(self.data_dir / "india_districts" / f"{slug}.geojson") or _empty(f"No district file for {slug}")

    def _find_district(self, district_code: str, state_code: Optional[str]) -> Tuple[Optional[str], Optional[dict]]:
        """Return (state_code, district feature). Exact code/name match only (no substring guessing)."""
        dc = _norm(district_code)
        slugs = [self._slug_for_state(state_code)] if state_code else list(self._district_manifest())
        for slug in [s for s in slugs if s]:
            fc = self._read(self.data_dir / "india_districts" / f"{slug}.geojson") or {}
            for feat in fc.get("features", []):
                p = feat.get("properties", {})
                if dc in (_norm(p.get("district_code", "")), _norm(p.get("NAME_2", ""))):
                    return self._code_for_slug(slug), feat
        return None, None

    # ─── Tehsils ──────────────────────────────────────────────────
    def _state_tehsils(self, state_code: str) -> List[dict]:
        fc = self._read(self.data_dir / "tehsils" / f"{state_code.upper()}.geojson") or {}
        return fc.get("features", [])

    def get_tehsils(self, district_code: str, state_code: Optional[str] = None) -> Dict[str, Any]:
        """Tehsils of one district, clipped to the district outline.

        Tehsils are 2018 units and districts 2021, so a tehsil can be split between a parent and a
        newly carved district; the clipped piece is what belongs to this district.
        """
        from shapely.geometry import mapping, shape

        sc, district = self._find_district(district_code, state_code)
        if district is None:
            return _empty(f"District '{district_code}' not found in state '{state_code}'")
        dcode = district["properties"].get("district_code")
        dgeom = shape(district["geometry"])
        out = []
        for feat in self._state_tehsils(sc):
            p = feat.get("properties", {})
            if dcode not in (p.get("district_codes") or [p.get("district_code")]):
                continue
            tgeom = shape(feat["geometry"])
            piece = tgeom.intersection(dgeom)
            if piece.is_empty:
                continue
            is_primary = (p.get("district_codes") or [p.get("district_code")])[0] == dcode
            # A secondary district must hold a real share of the tehsil (a 2021 split), not a border sliver
            # caused by the 2018-vs-2021 layers not lining up exactly.
            if not is_primary and piece.area < MIN_SECONDARY_TEHSIL_FRAC * tgeom.area:
                continue
            if piece.geom_type == "GeometryCollection":
                polys = [g for g in piece.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
                if not polys:
                    continue
                from shapely.ops import unary_union
                piece = unary_union(polys)
            props = dict(p)
            props["district_code"] = dcode
            props["fraction_in_district"] = round(piece.area / tgeom.area, 3)
            out.append({"type": "Feature", "id": p.get("tehsil_code"), "properties": props,
                        "geometry": mapping(piece)})
        out.sort(key=lambda f: f["properties"].get("tehsil_name", ""))
        return {"type": "FeatureCollection", "features": out,
                "metadata": {"state_code": sc, "district_code": dcode, "count": len(out),
                             "source": "geoBoundaries gbOpen IND ADM3 (2018), clipped to ADM2 (2021)"}}

    def _tehsil_area(self, tehsil_code: str, district_code: Optional[str], state_code: Optional[str]):
        """Shapely geometry of the tehsil (clipped to the district if given), plus its feature."""
        from shapely.geometry import shape

        tc = tehsil_code.upper()
        m = re.match(r"^TEH_([A-Z]{2})_", tc)
        sc = (state_code or (m.group(1) if m else "")).upper()
        states = [sc] if sc else [v.get("state_code") for v in self._district_manifest().values()]
        for s in [x for x in states if x]:
            for feat in self._state_tehsils(s):
                if feat.get("properties", {}).get("tehsil_code", "").upper() == tc:
                    geom = shape(feat["geometry"])
                    if district_code:
                        _, d = self._find_district(district_code, s)
                        if d is not None:
                            clipped = geom.intersection(shape(d["geometry"]))
                            if not clipped.is_empty and clipped.area > 0:
                                geom = clipped
                    return geom, feat, s
        return None, None, sc or None

    # ─── Villages ─────────────────────────────────────────────────
    def get_villages(self, district_code: Optional[str] = None, tehsil_code: Optional[str] = None,
                     bbox: Optional[str] = None, state_code: Optional[str] = None) -> Dict[str, Any]:
        from shapely.geometry import box, shape

        area, sc, ctx = None, state_code, {}
        if tehsil_code:
            area, feat, sc = self._tehsil_area(tehsil_code, district_code, state_code)
            if feat is not None:
                ctx = {"tehsil_code": feat["properties"].get("tehsil_code"),
                       "tehsil_name": feat["properties"].get("tehsil_name"),
                       "district_code": district_code, "state_code": sc}
        elif district_code:
            sc, d = self._find_district(district_code, state_code)
            if d is not None:
                area = shape(d["geometry"])
                ctx = {"district_code": d["properties"].get("district_code"), "state_code": sc}
        if area is None and bbox:
            try:
                minx, miny, maxx, maxy = (float(v) for v in bbox.split(","))
                area = box(minx, miny, maxx, maxy)
                ctx["area_from"] = "bbox"
            except (TypeError, ValueError):
                pass
        if area is None:
            return _empty("Could not resolve the tehsil/district geometry for village lookup")

        # 1. Official polygons supplied by the user
        if sc:
            official = self._official_villages(sc, area, ctx)
            if official is not None:
                return official

        # 2./3. OpenStreetMap
        return self._osm_villages(area, ctx)

    def _official_villages(self, state_code: str, area, ctx: dict) -> Optional[Dict[str, Any]]:
        from shapely.geometry import mapping, shape
        from shapely.prepared import prep

        fc = self._read(self.data_dir / "villages" / "official" / f"{state_code.upper()}.geojson")
        if not fc:
            return None
        pa = prep(area)
        out = []
        for f in fc.get("features", []):
            g = shape(f["geometry"])
            if not pa.intersects(g):
                continue
            inter = g.intersection(area)
            if inter.area < 0.5 * g.area:      # belongs to a neighbouring tehsil
                continue
            p = dict(f.get("properties", {}))
            p.setdefault("village_name", p.get("name") or p.get("NAME") or p.get("village") or "Village")
            p.update({"boundary_type": "official", **{k: v for k, v in ctx.items() if v}})
            p["area_ha"] = round(_geodesic_area_m2(g) / 1e4, 1)
            out.append({"type": "Feature", "id": p.get("village_code") or f.get("id"), "properties": p,
                        "geometry": mapping(g)})
        if not out:
            return None
        return {"type": "FeatureCollection", "features": out,
                "metadata": {"count": len(out), "boundary_type": "official",
                             "source": f"villages/official/{state_code.upper()}.geojson", **ctx}}

    def _overpass(self, area) -> Tuple[Optional[dict], Optional[str]]:
        minx, miny, maxx, maxy = area.bounds
        pad = 0.02                                   # include villages just outside so border cells are right
        bb = f"{miny - pad:.5f},{minx - pad:.5f},{maxy + pad:.5f},{maxx + pad:.5f}"
        query = (f"[out:json][timeout:{int(OVERPASS_TIMEOUT_S)}];"
                 f"(relation[\"boundary\"=\"administrative\"][\"admin_level\"~\"^(9|10)$\"]({bb}););out geom;"
                 f"(node[\"place\"~\"^(village|town|hamlet)$\"]({bb}););out body;")
        cache_dir = self.data_dir / "villages" / "_overpass_cache"
        cache_file = cache_dir / f"{hashlib.md5(query.encode()).hexdigest()[:16]}.json"
        cached = self._read(cache_file)
        if cached is not None:
            return cached, "cache"
        try:
            import httpx
        except ImportError:
            return None, None
        for url in OVERPASS_URLS:
            try:
                r = httpx.post(url, data={"data": query}, timeout=OVERPASS_TIMEOUT_S + 15,
                               headers={"User-Agent": "india-crop-platform/1.0"})
                if r.status_code != 200 or "json" not in r.headers.get("content-type", ""):
                    logger.warning("Overpass %s -> HTTP %s", url, r.status_code)
                    continue
                data = r.json()
                if data.get("remark") and "error" in data["remark"].lower():
                    logger.warning("Overpass %s remark: %s", url, data["remark"][:200])
                    continue
                cache_dir.mkdir(parents=True, exist_ok=True)
                with open(cache_file, "w", encoding="utf-8") as f:
                    json.dump(data, f)
                return data, url
            except Exception as e:  # noqa: BLE001
                logger.warning("Overpass %s failed: %s", url, e)
        return None, None

    def _osm_villages(self, area, ctx: dict) -> Dict[str, Any]:
        import shapely
        from shapely.geometry import LineString, MultiPoint, Point, mapping
        from shapely.ops import polygonize, unary_union
        from shapely.prepared import prep

        data, endpoint = self._overpass(area)
        if data is None:
            return _empty("OpenStreetMap (Overpass) is unreachable right now; try again in a minute.", **ctx)
        elements = data.get("elements", [])
        pa = prep(area)

        # 2. Real OSM village boundaries
        boundaries = []
        for el in elements:
            if el.get("type") != "relation":
                continue
            lines = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
                     for m in el.get("members", [])
                     if m.get("type") == "way" and m.get("role") in ("outer", "") and len(m.get("geometry", [])) >= 2]
            polys = list(polygonize(lines)) if lines else []
            if not polys:
                continue
            g = unary_union(polys)
            if not pa.intersects(g):
                continue
            inter = g.intersection(area)
            if inter.is_empty or inter.area < 0.5 * g.area:
                continue
            boundaries.append((el, inter))
        covered = sum(g.area for _, g in boundaries) / area.area if boundaries else 0.0
        if len(boundaries) >= 3 and covered >= 0.5:
            feats = [self._village_feature(el, g, "osm_admin_boundary", ctx) for el, g in boundaries]
            return self._village_fc(feats, "osm_admin_boundary", endpoint, ctx,
                                    note=f"OpenStreetMap village boundaries cover {covered:.0%} of the area.")

        # 3. Approximate: Voronoi around village/town points
        nodes = [el for el in elements if el.get("type") == "node" and "lat" in el]
        main = [n for n in nodes if n.get("tags", {}).get("place") in ("village", "town")]
        pts_src = main if len([n for n in main if pa.contains(Point(n["lon"], n["lat"]))]) >= 3 else nodes
        # de-duplicate identical coordinates
        seen, pts = set(), []
        for n in pts_src:
            key = (round(n["lon"], 6), round(n["lat"], 6))
            if key not in seen:
                seen.add(key)
                pts.append(n)
        inside = [n for n in pts if pa.contains(Point(n["lon"], n["lat"]))]
        if not inside:
            return _empty("No OpenStreetMap villages mapped inside this area.", **ctx,
                          overpass_endpoint=endpoint)
        if len(pts) == 1:
            cells = [area]
        else:
            env = area.envelope.buffer(0.1)
            vor = shapely.voronoi_polygons(MultiPoint([(n["lon"], n["lat"]) for n in pts]), extend_to=env)
            cells = list(vor.geoms)
        feats = []
        for n in inside:
            p = Point(n["lon"], n["lat"])
            cell = next((c for c in cells if c.contains(p) or c.touches(p)), None)
            if cell is None:
                continue
            g = cell.intersection(area)
            if g.is_empty:
                continue
            if g.geom_type == "GeometryCollection":
                g = unary_union([x for x in g.geoms if x.geom_type in ("Polygon", "MultiPolygon")])
            if g.geom_type == "MultiPolygon":            # keep the part containing the village point
                g = next((x for x in g.geoms if x.contains(p)), max(g.geoms, key=lambda x: x.area))
            feats.append(self._village_feature(n, g, "approximate_voronoi", ctx))
        feats.sort(key=lambda f: f["properties"]["village_name"])
        return self._village_fc(feats, "approximate_voronoi", endpoint, ctx, note=APPROX_NOTE)

    @staticmethod
    def _village_feature(el: dict, geom, boundary_type: str, ctx: dict) -> Dict[str, Any]:
        from shapely.geometry import mapping

        tags = el.get("tags", {})
        name = tags.get("name:en") or tags.get("name") or f"Unnamed {tags.get('place', 'settlement')} {el['id']}"
        props = {
            "village_code": f"VIL_OSM_{el['type'][0].upper()}{el['id']}",
            "village_name": name,
            "name_local": tags.get("name") if tags.get("name") != name else tags.get("name:hi"),
            "place": tags.get("place"),
            "boundary_type": boundary_type,
            "area_ha": round(_geodesic_area_m2(geom) / 1e4, 1),
            "source": "OpenStreetMap contributors (ODbL)",
            "osm_id": f"{el['type']}/{el['id']}",
        }
        pop = re.sub(r"[^0-9]", "", str(tags.get("population", "")))
        if pop:
            props["population"] = int(pop)
        if "lat" in el:
            props["village_point"] = [el["lon"], el["lat"]]
        props.update({k: v for k, v in ctx.items() if v})
        return {"type": "Feature", "id": props["village_code"], "properties": props,
                "geometry": mapping(geom.simplify(0.0002, preserve_topology=True))}

    @staticmethod
    def _village_fc(feats, boundary_type, endpoint, ctx, note) -> Dict[str, Any]:
        return {"type": "FeatureCollection", "features": feats,
                "metadata": {"count": len(feats), "boundary_type": boundary_type, "note": note,
                             "source": "OpenStreetMap contributors (ODbL) via Overpass",
                             "overpass_endpoint": endpoint, **{k: v for k, v in ctx.items() if v}}}


def _geodesic_area_m2(geom) -> float:
    try:
        from pyproj import Geod
        return abs(Geod(ellps="WGS84").geometry_area_perimeter(geom)[0])
    except Exception:  # noqa: BLE001
        lat = geom.centroid.y
        import math
        return geom.area * (111_320 ** 2) * math.cos(math.radians(lat))


boundary_service = BoundaryService()
