"""
Crop type classification router using CatBoost and physical feature extraction.
"""
from typing import Any, Dict, List, Optional, Tuple
from fastapi import APIRouter
from pydantic import BaseModel, Field

from backend.services.catboost_service import catboost_service

router = APIRouter(tags=["Classification"])


class ClassifyFieldRequest(BaseModel):
    field_bbox: Tuple[float, float, float, float] = Field(
        ..., description="(minx, miny, maxx, maxy) coordinates of the parcel"
    )
    year: int = Field(2024, description="Agricultural season year")
    geotiff_path: Optional[str] = Field(None, description="Optional path to local GeoTIFF chip")


@router.post("/classify-field")
def classify_field(req: ClassifyFieldRequest) -> Dict[str, Any]:
    """
    Classifies a parcel into crop types ('wheat', 'rice', 'mustard', 'sugarcane', 'cotton', 'bare_soil')
    using the CatBoost model trained on 24 physical vegetation & soil indices.
    """
    from fastapi import HTTPException
    import logging
    logger = logging.getLogger("classification_router")
    try:
        return catboost_service.predict_field(
            field_bbox=req.field_bbox,
            year=req.year,
        )
    except Exception as e:
        logger.error(f"Classification failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
