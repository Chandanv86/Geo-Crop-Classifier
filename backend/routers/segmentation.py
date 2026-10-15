"""
Field segmentation routes (SAM 2, FTW, Classical CV, Batch Village Parcels).
"""
from typing import Any, Dict, Optional
from fastapi import APIRouter
from pydantic import BaseModel, Field

from backend.services.segmentation_service import segmentation_service

router = APIRouter(tags=["Segmentation"])


class SegmentPointRequest(BaseModel):
    geotiff_path: str = Field(..., description="Path to input GeoTIFF raster")
    click_lat: float = Field(..., description="Field click latitude")
    click_lon: float = Field(..., description="Field click longitude")


class VillageSegmentRequest(BaseModel):
    bbox: str = Field(..., description="Comma-separated bounding box: minx,miny,maxx,maxy")
    village_geometry: Optional[Dict[str, Any]] = Field(
        None,
        description="Full GeoJSON geometry of the village polygon for wall-to-wall coverage",
    )


@router.post("/segment")
def segment_field(req: SegmentPointRequest) -> Dict[str, Any]:
    """Single point parcel segmentation with automated fallback tiers."""
    return segmentation_service.segment_point(
        geotiff_path=req.geotiff_path,
        click_lat=req.click_lat,
        click_lon=req.click_lon,
    )


@router.post("/segment-village")
def segment_village(req: VillageSegmentRequest) -> Dict[str, Any]:
    """
    Wall-to-wall batch parcel segmentation across the entire village polygon.
    Returns GeoJSON FeatureCollection of field polygons covering 100% of the area.
    """
    return segmentation_service.segment_village_parcels(
        req.bbox, village_geometry=req.village_geometry
    )
