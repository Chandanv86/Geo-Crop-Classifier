"""
WorldCereal Service: field-level crop classification from Sentinel time series.

POST /classify-crop (also answered at /classify-field) runs the season crop model (crop_model.py):
  field polygon + season -> openEO dekad time series (same graph as training) + Open-Meteo weather
  -> training preprocessing (scripts/training/common.py) -> TempCNN -> top-3 crops, "uncertain" flag.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import crop_model

logger = logging.getLogger("worldcereal_service")
app = FastAPI(title="WorldCereal Service", version="0.4.0")


class ClassifyCropRequest(BaseModel):
    field_geometry: Optional[Dict[str, Any]] = Field(None, description="GeoJSON polygon (EPSG:4326) of the field")
    field_bbox: Optional[Tuple[float, float, float, float]] = Field(None, description="used if no geometry")
    year: int = Field(..., ge=2017, description="rabi Y = Sep (Y-1)..May Y; kharif Y = Apr..Dec Y")
    season: str = Field("auto", description="rabi | kharif | both | auto (latest finished season of `year`)")


def _bbox_polygon(b):
    minx, miny, maxx, maxy = b
    return {"type": "Polygon", "coordinates": [[[minx, miny], [maxx, miny], [maxx, maxy], [minx, maxy], [minx, miny]]]}


def classify_crop_pipeline(geometry: Optional[dict], bbox, year: int, season: str = "auto") -> Dict[str, Any]:
    if geometry is None:
        if bbox is None:
            raise ValueError("give field_geometry or field_bbox")
        geometry = _bbox_polygon(bbox)
    if season not in ("auto", "both", "rabi", "kharif"):
        raise ValueError("season must be rabi, kharif, both or auto")
    results = {s: crop_model.classify(geometry, s, year) for s in crop_model.seasons_to_run(year, season)}
    main = results[list(results)[-1]]
    return {**main, "seasons": results}


@app.get("/health")
def health():
    crop = {}
    for s in ("rabi", "kharif"):
        try:
            crop[s] = crop_model.load_model(s)["file"]
        except Exception as e:  # noqa: BLE001
            crop[s] = f"unavailable: {e}"
    return {"status": "ok", "crop_models": crop}


def _http(fn, *args):
    try:
        return fn(*args)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:  # noqa: BLE001
        logger.exception("classification failed")
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}")


@app.post("/classify-crop")
def classify_crop(req: ClassifyCropRequest):
    return _http(classify_crop_pipeline, req.field_geometry, req.field_bbox, req.year, req.season)


@app.post("/classify-field")
def classify_field(req: ClassifyCropRequest):
    """Same as /classify-crop; kept because the frontend and orchestrator call this path."""
    return _http(classify_crop_pipeline, req.field_geometry, req.field_bbox, req.year, req.season)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8004)
