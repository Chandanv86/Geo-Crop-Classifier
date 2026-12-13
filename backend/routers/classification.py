"""
Crop type classification router.

Forwards the drawn field to the season crop model in services/worldcereal_service (POST /classify-crop):
Sentinel-1/2 dekad time series from CDSE openEO + weather -> TempCNN trained on public field labels.
"""
import logging
from typing import Any, Dict, Optional, Tuple

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.config import settings

router = APIRouter(tags=["Classification"])
logger = logging.getLogger("classification_router")


class ClassifyFieldRequest(BaseModel):
    field_bbox: Tuple[float, float, float, float] = Field(
        ..., description="(minx, miny, maxx, maxy) coordinates of the parcel"
    )
    year: int = Field(2024, description="Agricultural season year")
    field_geometry: Optional[Dict[str, Any]] = Field(None, description="GeoJSON polygon of the field (EPSG:4326)")
    season: str = Field("auto", description="rabi | kharif | both | auto")


@router.post("/classify-field")
def classify_field(req: ClassifyFieldRequest) -> Dict[str, Any]:
    """Season crop type for one field (can take minutes on a cold cache: openEO fetch)."""
    url = f"{settings.WORLDCEREAL_SERVICE_URL.rstrip('/')}/classify-crop"
    try:
        r = httpx.post(url, timeout=900, json={
            "field_geometry": req.field_geometry, "field_bbox": list(req.field_bbox),
            "year": req.year, "season": req.season})
    except httpx.HTTPError as e:
        logger.error("crop service unreachable at %s: %s", url, e)
        raise HTTPException(status_code=502, detail=f"crop service unreachable ({url}): {e}")
    if r.status_code != 200:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise HTTPException(status_code=r.status_code, detail=detail)
    return r.json()
