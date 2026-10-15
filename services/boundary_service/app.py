"""
Boundary Service
=================
Serves state -> district -> village administrative boundaries to the frontend.

STATUS: functional skeleton. Reads GeoJSON from ./data (NOT included in this
zip — see README.md "GAPS" #1) and exposes it over REST. Village-level vector
tiles are NOT implemented here (see gap note below) — this returns raw
GeoJSON, which is fine for state/district level but will NOT scale to
~640,000 Indian villages without switching to MVT vector tiles served by
Martin/pg_tileserv (PLAN.md Part 1.2).
"""
import json
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

DATA_DIR = Path(os.getenv("BOUNDARY_DATA_DIR", Path(__file__).parent / "data"))

app = FastAPI(title="Boundary Service", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # TODO tighten in production
    allow_methods=["GET"],
    allow_headers=["*"],
)


def _load_geojson(path: Path) -> dict:
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                f"Boundary file not found: {path}. This repo ships WITHOUT the "
                "actual boundary shapefiles/GeoJSON (data volume + licensing "
                "review needed — see README.md GAPS #1). Populate ./data "
                "yourself from Datameet/Bhuvan/Census 2011 sources."
            ),
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/health")
def health():
    return {"status": "ok", "data_dir_exists": DATA_DIR.exists()}


@app.get("/states")
def get_states():
    """Country-level view: all state/UT boundaries, simplified for low-zoom rendering."""
    return _load_geojson(DATA_DIR / "states_simplified.geojson")


@app.get("/states/{state_code}/districts")
def get_districts(state_code: str):
    """District boundaries for a single clicked state."""
    return _load_geojson(DATA_DIR / "districts" / f"{state_code}.geojson")


@app.get("/districts/{district_code}/villages")
def get_villages(
    district_code: str,
    bbox: Optional[str] = Query(
        None, description="minx,miny,maxx,maxy — recommended once you switch to vector tiles"
    ),
):
    """
    Village/town boundaries for a single clicked district.

    GAP: at true village density (500-2000+ villages per district in many
    states) this naive GeoJSON approach is NOT production-viable. This
    endpoint is a placeholder to unblock frontend development; replace with
    a vector-tile endpoint (see infra/ and PLAN.md Part 1.2) before
    launching beyond a couple of pilot districts.
    """
    return _load_geojson(DATA_DIR / "villages" / f"{district_code}.geojson")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8001)
