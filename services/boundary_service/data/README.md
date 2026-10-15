# Boundary data goes here (NOT shipped in this repo)

This directory is intentionally empty in the zip. You must populate it
yourself:

```
data/
├── states_simplified.geojson        # All India states/UTs, Douglas-Peucker
│                                     # simplified for low-zoom rendering
├── districts/
│   ├── HR.geojson                   # One file per state, districts within it
│   ├── UP.geojson
│   └── ...
└── villages/
    ├── HR_KARNAL.geojson             # One file per district, villages within it
    └── ...
```

## Where to actually get this data (see PLAN.md Part 2.1 for full detail)

- **States/Districts**: `data.gov.in` district shapefiles, cross-checked against
  Datameet's community India-boundaries GitHub repo. **Do NOT use raw GADM**
  for anything customer-facing in India — it mis-renders disputed borders
  (J&K, Arunachal Pradesh) relative to India's official position.
- **Villages**: Census of India 2011 village-boundary shapefiles (the
  exhaustive ~640,000-village dataset), cross-validated/gap-filled against
  Bhuvan's village/panchayat WFS layer.

## Conversion (shapefile -> GeoJSON, simplified)

```bash
pip install geopandas mapshaper-cli  # or use `ogr2ogr` / `mapshaper` CLI directly
ogr2ogr -f GeoJSON states_simplified.geojson raw_states.shp
mapshaper states_simplified.geojson -simplify 10% -o states_simplified.geojson
```

This step is a genuine multi-day data-engineering task on its own — budget
for it (see root README.md "Gaps" section, Gap #1).
