"""
Imagery Service — FastAPI app tying together the provider clients + mosaic
utility. Given a field-click point, returns a locally-cached GeoTIFF path
ready for the segmentation service.
"""
import os
import uuid
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import esri_wayback_client as esri
import mosaic

app = FastAPI(title="Imagery Service", version="0.1.0")

CACHE_DIR = Path(os.getenv("IMAGERY_CACHE_DIR", "/tmp/imagery_cache"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)
USE_ESRI_WAYBACK = os.getenv("USE_ESRI_WAYBACK", "false").lower() == "true"


class FieldClickRequest(BaseModel):
    lat: float
    lon: float
    zoom: int = 19
    tile_radius: int = 2


@app.get("/health")
def health():
    return {"status": "ok", "esri_enabled": USE_ESRI_WAYBACK}


@app.post("/imagery/for-field-click")
def imagery_for_field_click(req: FieldClickRequest):
    """
    GAP: no S3 caching wired up yet (PLAN.md Part 9.2) — every call refetches
    tiles from the provider. Add a cache keyed on (bbox_rounded, release/date)
    before load-testing this endpoint.
    """
    if not USE_ESRI_WAYBACK:
        raise HTTPException(
            status_code=501,
            detail=(
                "ESRI Wayback is disabled by default (licensing gap — see "
                "README.md Gap #3). Set USE_ESRI_WAYBACK=true only for local "
                "prototyping, or implement bhuvan_client.py / "
                "sentinel2_fallback_client.py as your primary source."
            ),
        )
    out_path = CACHE_DIR / f"{uuid.uuid4().hex}.tif"
    with httpx.Client() as client:
        releases = esri.list_releases(client)
        latest = max(releases, key=lambda r: r.release_number)
        tiles = esri.fetch_aoi_tiles(
            client, latest.release_number, req.lat, req.lon, req.zoom, req.tile_radius
        )
    mosaic.mosaic_tiles_to_geotiff(tiles, req.zoom, str(out_path))
    return {"geotiff_path": str(out_path), "release_date": latest.release_date}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8002)
