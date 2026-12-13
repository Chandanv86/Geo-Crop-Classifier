"""
Rebuild the India admin-boundary hierarchy (State -> District -> Tehsil) from ONE source,
so every level nests inside its parent.

Why: the previous files mixed three sources (Natural Earth states, a 2011-era GADM-style
district layer with 594 districts, geoBoundaries 2018 tehsils). They did not line up:
88 districts stuck out of their state by >5%, Telangana's districts sat inside Andhra
Pradesh, Ladakh inside J&K, and some tehsils were filed under the wrong state.

Source: geoBoundaries gbOpen, India (pinned snapshot below)
  ADM2 = 735 districts (Pathways Data / lgdirectory.gov.in, 2021)
  ADM3 = 6,820 sub-districts / tehsils (same producer, 2018)
  ADM1 is only used to assign each district to its state.

Construction:
  1. Each district is assigned to the state it overlaps most (plus a few enclave overrides).
     It is NOT clipped: ADM1 is 2011-era and coarser than the 2021 districts.
  2. District polygons are simplified as a *coverage* (shared borders stay shared, no gaps).
  3. Each state polygon = union of its simplified districts, so districts nest exactly.
  4. Each tehsil is assigned to the state it overlaps most, and gets the list of districts
     it overlaps (2018 tehsils are sometimes split by 2021 districts); the API clips a
     tehsil to the selected district at request time.

Outputs (written to BOTH the backend data dir and the frontend static dir):
  admin1_india.geojson, india_districts/{slug}.geojson + _manifest.json,
  tehsils/{STATE_CODE}.geojson + _manifest.json (backend only), _sources_india.json

Usage:
  python scripts/build_india_boundaries.py            # download (cached) + build
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import shapely
from shapely.geometry import mapping, shape
from shapely.strtree import STRtree
from shapely.validation import make_valid

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "geoboundaries"
BACKEND_DATA = ROOT / "services" / "boundary_service" / "data"
FRONTEND_DATA = ROOT / "frontend" / "public" / "boundaries"

SNAPSHOT = "1c423398df24ddf6e730b116567d2181c9782778d0459c3f3b76ca2f9f12b6bc"
BASE = f"https://www.geoboundaries.org/data/snapshots/{SNAPSHOT}/gbOpen/IND"
LEVELS = {
    "ADM1": f"{BASE}/ADM1/geoBoundaries-IND-ADM1_simplified.geojson",
    "ADM2": f"{BASE}/ADM2/geoBoundaries-IND-ADM2_simplified.geojson",
    "ADM3": f"{BASE}/ADM3/geoBoundaries-IND-ADM3_simplified.geojson",
}

DISTRICT_SIMPLIFY_DEG = 0.002   # ~200 m; coverage simplification keeps shared borders shared
STATE_SIMPLIFY_DEG = 0.006     # ~600 m; states are only shown at country zoom
COORD_DP = 5                    # ~1 m

# ISO 3166-2 suffix -> (app state code, display name, slug). App codes match the existing
# tehsil files / frontend STATE_CODE_MAP.
STATES = {
    "AN": ("AN", "Andaman and Nicobar Islands", "andaman-and-nicobar"),
    "AP": ("AP", "Andhra Pradesh", "andhra-pradesh"),
    "AR": ("AR", "Arunachal Pradesh", "arunachal-pradesh"),
    "AS": ("AS", "Assam", "assam"),
    "BR": ("BR", "Bihar", "bihar"),
    "CH": ("CH", "Chandigarh", "chandigarh"),
    "CT": ("CG", "Chhattisgarh", "chhattisgarh"),
    "CG": ("CG", "Chhattisgarh", "chhattisgarh"),
    "DH": ("DN", "Dadra and Nagar Haveli and Daman and Diu", "dadra-and-nagar-haveli-and-daman-and-diu"),
    "DN": ("DN", "Dadra and Nagar Haveli and Daman and Diu", "dadra-and-nagar-haveli-and-daman-and-diu"),
    "DL": ("DL", "Delhi", "delhi"),
    "GA": ("GA", "Goa", "goa"),
    "GJ": ("GJ", "Gujarat", "gujarat"),
    "HR": ("HR", "Haryana", "haryana"),
    "HP": ("HP", "Himachal Pradesh", "himachal-pradesh"),
    "JK": ("JK", "Jammu and Kashmir", "jammu-and-kashmir"),
    "JH": ("JH", "Jharkhand", "jharkhand"),
    "KA": ("KA", "Karnataka", "karnataka"),
    "KL": ("KL", "Kerala", "kerala"),
    "LA": ("LA", "Ladakh", "ladakh"),
    "LD": ("LD", "Lakshadweep", "lakshadweep"),
    "MP": ("MP", "Madhya Pradesh", "madhya-pradesh"),
    "MH": ("MH", "Maharashtra", "maharashtra"),
    "MN": ("MN", "Manipur", "manipur"),
    "ML": ("ML", "Meghalaya", "meghalaya"),
    "MZ": ("MZ", "Mizoram", "mizoram"),
    "NL": ("NL", "Nagaland", "nagaland"),
    "OR": ("OR", "Odisha", "odisha"),
    "OD": ("OR", "Odisha", "odisha"),
    "PY": ("PY", "Puducherry", "puducherry"),
    "PB": ("PB", "Punjab", "punjab"),
    "RJ": ("RJ", "Rajasthan", "rajasthan"),
    "SK": ("SK", "Sikkim", "sikkim"),
    "TN": ("TN", "Tamil Nadu", "tamil-nadu"),
    "TG": ("TS", "Telangana", "telangana"),
    "TS": ("TS", "Telangana", "telangana"),
    "TR": ("TR", "Tripura", "tripura"),
    "UP": ("UP", "Uttar Pradesh", "uttar-pradesh"),
    "UT": ("UK", "Uttarakhand", "uttarakhand"),
    "UK": ("UK", "Uttarakhand", "uttarakhand"),
    "WB": ("WB", "West Bengal", "west-bengal"),
}
# Enclaves / small UTs that a 2011 state polygon assigns wrongly by overlap.
DISTRICT_STATE_OVERRIDE = {"Yanam": "PY", "Mahe": "PY", "Karaikal": "PY", "Puducherry": "PY",
                           "Daman": "DN", "Diu": "DN", "Dadra and Nagar Haveli": "DN", "Dadra & Nagar Haveli": "DN",
                           "Lakshadweep": "LD"}
NO_DATA_NAMES = {"DATA NOT AVAILABLE"}
NAME_FALLBACK = {re.sub(r"[^a-z]", "", v[1].lower().replace("&", "and")): k for k, v in STATES.items()}
NAME_FALLBACK.update({"andamanandnicobar": "AN", "jammuandkashmir": "JK", "nctofdelhi": "DL"})


def slug_code(name: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", name.upper()).strip("_")


def fetch(level: str) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"IND_{level}_{SNAPSHOT[:12]}.geojson"
    if not path.exists():
        print(f"downloading {level} ...", flush=True)
        req = urllib.request.Request(LEVELS[level], headers={"User-Agent": "india-boundary-builder/1.0"})
        with urllib.request.urlopen(req, timeout=600) as r:
            path.write_bytes(r.read())
    raw = path.read_bytes()
    return {"data": json.loads(raw), "sha256": hashlib.sha256(raw).hexdigest(), "url": LEVELS[level]}


def polys_only(g):
    """Keep only the polygonal part of a geometry (intersections can yield lines/points)."""
    if g.is_empty:
        return g
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    parts = [p for p in getattr(g, "geoms", []) if p.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.union_all(parts) if parts else shapely.geometry.Polygon()


def round_geom(g):
    return shapely.set_precision(g, 10 ** -COORD_DP)


def state_key(props: dict) -> str:
    iso = (props.get("shapeISO") or "").replace("IN-", "")
    if iso in STATES:
        return iso
    k = re.sub(r"[^a-z]", "", props["shapeName"].lower().replace("&", "and"))
    if k in NAME_FALLBACK:
        return NAME_FALLBACK[k]
    raise KeyError(f"Unknown state: {props}")


def write_json(obj, *paths: Path):
    txt = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")


def main() -> int:
    src = {lvl: fetch(lvl) for lvl in LEVELS}
    adm1 = src["ADM1"]["data"]["features"]
    adm2 = src["ADM2"]["data"]["features"]
    adm3 = src["ADM3"]["data"]["features"]
    print(f"ADM1 {len(adm1)}  ADM2 {len(adm2)}  ADM3 {len(adm3)}")

    # ---- states (for assignment only) ----
    s_keys, s_geoms = [], []
    for f in adm1:
        s_keys.append(STATES[state_key(f["properties"])][0])
        s_geoms.append(make_valid(shape(f["geometry"])))
    s_tree = STRtree(s_geoms)

    def best_state(g):
        best, best_a = None, 0.0
        for i in s_tree.query(g):
            a = g.intersection(s_geoms[i]).area
            if a > best_a:
                best, best_a = i, a
        return best, best_a

    # ---- districts: assign, clip, coverage-simplify ----
    # Districts are NOT clipped to ADM1: ADM1 is 2011-era and coarse on coasts/islands, while the
    # districts are 2021 (e.g. 7 Bhadradri mandals moved to AP in 2014). ADM1 only decides the state.
    d_rows, unassigned = [], []
    for f in adm2:
        name = f["properties"]["shapeName"].strip()
        g = polys_only(make_valid(shape(f["geometry"])))
        if name.upper() in NO_DATA_NAMES:
            unassigned.append(g)
            continue
        if name in DISTRICT_STATE_OVERRIDE:
            state = DISTRICT_STATE_OVERRIDE[name]
        else:
            i, a = best_state(g)
            if i is None:
                print("  district with no state:", name)
                continue
            state = s_keys[i]
            if a / g.area < 0.6:
                print(f"  note: district {name} only {a / g.area:.0%} inside {state} (ADM1); assigned anyway")
        d_rows.append({"name": name, "state": state, "shape_id": f["properties"].get("shapeID"), "geom": g})
    print(f"  {len(unassigned)} 'data not available' polygon(s) left out of the district lists")

    cov = shapely.coverage_simplify([r["geom"] for r in d_rows], DISTRICT_SIMPLIFY_DEG)
    for r, g in zip(d_rows, cov):
        r["geom"] = polys_only(make_valid(round_geom(g)))

    # unique district codes within a state
    used = defaultdict(set)
    for r in sorted(d_rows, key=lambda r: (r["state"], r["name"])):
        base = slug_code(r["name"]) or "DISTRICT"
        code, n = base, 2
        while code in used[r["state"]]:
            code, n = f"{base}_{n}", n + 1
        used[r["state"]].add(code)
        r["code"] = code

    by_state = defaultdict(list)
    for r in d_rows:
        by_state[r["state"]].append(r)

    code_info = {}
    for iso, (code, name, slug) in STATES.items():
        code_info.setdefault(code, (name, slug))

    # ---- states = union of their districts ----
    admin1_feats, manifest, state_geoms = [], {}, []
    for code, rows in sorted(by_state.items()):
        name, slug = code_info[code]
        sgeom = polys_only(make_valid(shapely.union_all([r["geom"] for r in rows])))
        state_geoms.append(sgeom)
        admin1_feats.append({"type": "Feature", "id": code,
                             "properties": {"name": name, "state_code": code, "slug": slug, "adm0_a3": "IND",
                                            "district_count": len(rows)},
                             "geometry": mapping(sgeom)})
        feats = [{"type": "Feature", "id": f"{code}_{r['code']}",
                  "properties": {"NAME_1": name, "NAME_2": r["name"], "district_code": r["code"],
                                 "state_code": code, "shape_id": r["shape_id"]},
                  "geometry": mapping(r["geom"])} for r in sorted(rows, key=lambda r: r["name"])]
        fc = {"type": "FeatureCollection", "features": feats}
        write_json(fc, BACKEND_DATA / "india_districts" / f"{slug}.geojson",
                   FRONTEND_DATA / "india_districts" / f"{slug}.geojson")
        size_kb = round(len(json.dumps(fc, separators=(",", ":"))) / 1024, 1)
        manifest[slug] = {"district_count": len(feats), "size_kb": size_kb, "state_code": code, "name": name}
    write_json(manifest, BACKEND_DATA / "india_districts" / "_manifest.json",
               FRONTEND_DATA / "india_districts" / "_manifest.json")
    # States are drawn at country zoom only: simplify them more (as a coverage, so borders stay shared).
    # Small UTs / island groups (< ~1 deg^2) keep full detail, or the 600 m tolerance would eat them.
    for f, g, raw in zip(admin1_feats, shapely.coverage_simplify(state_geoms, STATE_SIMPLIFY_DEG), state_geoms):
        keep = raw if raw.area < 1.0 else g
        f["geometry"] = mapping(polys_only(make_valid(round_geom(keep))))
    write_json({"type": "FeatureCollection", "features": admin1_feats},
               BACKEND_DATA / "admin1_india.geojson", FRONTEND_DATA / "admin1_india.geojson")
    print(f"states {len(admin1_feats)}, districts {len(d_rows)}")

    # ---- tehsils ----
    d_geoms = [r["geom"] for r in d_rows]
    d_tree = STRtree(d_geoms)
    st_union = {f["properties"]["state_code"]: g for f, g in zip(admin1_feats, state_geoms)}  # unsimplified
    st_codes = list(st_union)
    st_tree = STRtree([st_union[c] for c in st_codes])
    teh_by_state = defaultdict(list)
    teh_used = defaultdict(set)
    skipped = 0
    for f in adm3:
        g = make_valid(shape(f["geometry"]))
        if g.area <= 0:
            continue
        best, best_a = None, 0.0
        for i in st_tree.query(g):
            a = g.intersection(st_union[st_codes[i]]).area
            if a > best_a:
                best, best_a = st_codes[i], a
        if best is None or best_a / g.area < 0.2:
            skipped += 1
            continue
        overlaps = []
        for i in d_tree.query(g):
            r = d_rows[i]
            if r["state"] != best:
                continue
            frac = g.intersection(d_geoms[i]).area / g.area
            if frac >= 0.02:
                overlaps.append((frac, r["code"]))
        overlaps.sort(reverse=True)
        if not overlaps:
            skipped += 1
            continue
        name = f["properties"]["shapeName"].strip()
        base = f"TEH_{best}_{slug_code(name)}"
        code, n = base, 2
        while code in teh_used[best]:
            code, n = f"{base}_{n}", n + 1
        teh_used[best].add(code)
        teh_by_state[best].append({
            "type": "Feature", "id": code,
            "properties": {"tehsil_code": code, "tehsil_name": name, "state_code": best,
                           "district_code": overlaps[0][1],
                           "district_codes": [c for _, c in overlaps],
                           "district_overlap": [round(fr, 3) for fr, _ in overlaps],
                           "shape_id": f["properties"].get("shapeID")},
            "geometry": mapping(round_geom(g)),
        })
    t_manifest = {}
    for code, feats in sorted(teh_by_state.items()):
        write_json({"type": "FeatureCollection", "features": feats}, BACKEND_DATA / "tehsils" / f"{code}.geojson")
        t_manifest[code] = {"state_code": code, "count": len(feats), "file": f"{code}.geojson"}
    write_json(t_manifest, BACKEND_DATA / "tehsils" / "_manifest.json")
    print(f"tehsils {sum(len(v) for v in teh_by_state.values())} (skipped {skipped})")

    sources = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "builder": "scripts/build_india_boundaries.py",
        "source": "geoBoundaries gbOpen IND (Pathways Data Pvt. Ltd., lgdirectory.gov.in; ADM1 DataMeet)",
        "license_note": "geoBoundaries gbOpen; see https://www.geoboundaries.org for per-layer licence terms",
        "files": {lvl: {"url": s["url"], "sha256": s["sha256"]} for lvl, s in src.items()},
        "district_simplify_deg": DISTRICT_SIMPLIFY_DEG,
        "notes": "States are the union of their districts, so districts nest exactly. Tehsils (2018) may "
                 "span several 2021 districts; the API clips them to the selected district.",
    }
    write_json(sources, BACKEND_DATA / "_sources_india.json", FRONTEND_DATA / "_sources_india.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
