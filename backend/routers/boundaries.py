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
    district_code: Optional[str] = Query(None, description="Clip the tehsil to this district (e.g. NAGAUR)"),
    state_code: Optional[str] = Query(None, description="State code (e.g. RJ)"),
    bbox: Optional[str] = Query(None, description="minx,miny,maxx,maxy, used only if the tehsil code is unknown"),
) -> Dict[str, Any]:
    """Villages of a tehsil (e.g. TEH_RJ_JAYAL). metadata.boundary_type says whether the polygons are
    official, OpenStreetMap boundaries, or approximate Voronoi areas around OSM village points."""
    return boundary_service.get_villages(tehsil_code=tehsil_code, district_code=district_code,
                                         state_code=state_code, bbox=bbox)


@router.get("/districts/{district_code}/villages")
def get_villages(
    district_code: str,
    state_code: Optional[str] = Query(None, description="State code (e.g. HR)"),
    bbox: Optional[str] = Query(None, description="minx,miny,maxx,maxy bounding box filter"),
) -> Dict[str, Any]:
    """Villages of a whole district (e.g. KARNAL). Large districts can take a while on first call."""
    return boundary_service.get_villages(district_code=district_code, state_code=state_code, bbox=bbox)
