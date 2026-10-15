"""
Administrative boundary routes — Full deep hierarchy:
  India -> State -> District -> Tehsil -> Village
"""
from typing import Any, Dict, Optional
from fastapi import APIRouter, Query

from backend.services.boundary_service import boundary_service

router = APIRouter(tags=["Boundaries"])


@router.get("/states")
def get_states() -> Dict[str, Any]:
    """Returns country-level state boundaries (GeoJSON FeatureCollection)."""
    return boundary_service.get_states()


@router.get("/states/{state_code}/districts")
def get_districts(state_code: str) -> Dict[str, Any]:
    """Returns district boundaries for the given state code (e.g. HR)."""
    return boundary_service.get_districts(state_code)


@router.get("/districts/{district_code}/tehsils")
def get_tehsils(
    district_code: str,
    state_code: Optional[str] = Query(None, description="State code (e.g. HR) for faster lookup"),
) -> Dict[str, Any]:
    """Returns tehsil (sub-district) boundaries for the given district code (e.g. KARNAL).
    Optionally provide state_code for faster lookup."""
    return boundary_service.get_tehsils(district_code, state_code=state_code)


@router.get("/tehsils/{tehsil_code}/villages")
def get_villages_by_tehsil(
    tehsil_code: str,
    bbox: Optional[str] = Query(None, description="minx,miny,maxx,maxy bounding box for Overpass fetch"),
) -> Dict[str, Any]:
    """Returns village boundaries for the given tehsil code (e.g. TEH_KARNAL)."""
    return boundary_service.get_villages(tehsil_code=tehsil_code, bbox=bbox)


@router.get("/districts/{district_code}/villages")
def get_villages(
    district_code: str,
    bbox: Optional[str] = Query(None, description="minx,miny,maxx,maxy bounding box filter"),
) -> Dict[str, Any]:
    """Returns all village boundaries for the given district code (e.g. KARNAL)."""
    return boundary_service.get_villages(district_code=district_code, bbox=bbox)
