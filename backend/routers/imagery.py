"""
Satellite and aerial imagery endpoints.
"""
from typing import Any, Dict
from fastapi import APIRouter
from pydantic import BaseModel, Field

from backend.services.imagery_service import imagery_service

router = APIRouter(tags=["Imagery"])


class FieldClickRequest(BaseModel):
    lat: float = Field(..., description="Latitude coordinate")
    lon: float = Field(..., description="Longitude coordinate")
    zoom: int = Field(19, description="Web Mercator zoom level")
    tile_radius: int = Field(2, description="Tile radius around point")


@router.post("/imagery/for-field-click")
def imagery_for_field_click(req: FieldClickRequest) -> Dict[str, Any]:
    """
    Given a field-click point (lat, lon), fetches or caches high-res GeoTIFF raster chip.
    """
    return imagery_service.get_imagery_for_point(
        lat=req.lat,
        lon=req.lon,
        zoom=req.zoom,
        tile_radius=req.tile_radius,
    )
