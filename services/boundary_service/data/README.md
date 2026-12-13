# Boundary data (India)

| Level | File(s) | Count | Source |
|---|---|---|---|
| State | `admin1_india.geojson` | 36 | union of its districts (so districts always nest) |
| District | `india_districts/{slug}.geojson` + `_manifest.json` | 734 | geoBoundaries gbOpen IND ADM2 (Pathways Data / lgdirectory.gov.in, 2021) |
| Tehsil | `tehsils/{STATE_CODE}.geojson` + `_manifest.json` | 6,816 | geoBoundaries gbOpen IND ADM3 (2018) |
| Village | see below | ~6.4 lakh in India | no open nationwide layer in this repo |

Rebuild (downloads the pinned snapshot into `.cache/geoboundaries/`, then writes these files
here AND to `frontend/public/boundaries/`):

```bash
python scripts/build_india_boundaries.py
```

Provenance and checksums: `_sources_india.json`.

Tehsils are 2018 units and districts 2021 units, so a tehsil can be split by a newer district.
Each tehsil lists `district_codes`; the API clips it to the selected district.

## Villages

`GET /api/tehsils/{tehsil_code}/villages?state_code=..&district_code=..` resolves villages in order:

1. **Official polygons (recommended):** put a GeoJSON of village polygons for a state at
   `villages/official/{STATE_CODE}.geojson` (e.g. `RJ.geojson`), for example Census-2011 village
   polygons (SHRUG "open polygons"), Bhuvan, or a state land-records portal. Any properties are
   kept; `village_name` (or `name`) is used as the label. Check the licence of your source.
2. **OpenStreetMap village boundaries** (admin_level 9/10), used when they cover >=50% of the tehsil.
   These are rare in India.
3. **Approximate village areas:** Voronoi cells around OpenStreetMap village/town points, clipped to
   the tehsil. Flagged `boundary_type: "approximate_voronoi"`. Good for navigation and choosing an AOI,
   NOT legal boundaries.

Overpass responses are cached in `villages/_overpass_cache/`. Endpoints are tried in order from the
`OVERPASS_URLS` env var (comma-separated).

`villages/AUTOGEN/` and `villages/HR/` contain old synthetic sample data and are no longer read.
