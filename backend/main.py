"""
WorldCereal India Platform - Main Unified Backend Application

Orchestrates all platform services:
1. Boundary Service (State -> District -> Village drilldown)
2. Imagery Service (High-res GeoTIFF chip fetching)
3. Segmentation Service (SAM2 + FTW + Classical CV + Batch parcel generation)
4. Classification Service (CatBoost model on 24 physical features)
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Dict

# Ensure pyproj PROJ data directory is active to avoid conflicts with external GDAL/PostGIS
try:
    import pyproj
    data_dir = pyproj.datadir.get_data_dir()
    os.environ["PROJ_DATA"] = data_dir
    os.environ["PROJ_LIB"] = data_dir
except Exception:
    pass

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings
from backend.routers import boundaries, classification, imagery, segmentation
from backend.services.catboost_service import catboost_service

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("backend.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup & shutdown lifecycle hooks."""
    logger.info("Initializing WorldCereal India Unified Backend...")
    # Preload CatBoost model
    try:
        catboost_service.load()
        if catboost_service.is_ready:
            logger.info("CatBoost crop classification model ready.")
        else:
            logger.warning("CatBoost model running in heuristic fallback mode.")
    except Exception as e:
        logger.error(f"Error during CatBoost model initialization: {e}")
    yield
    logger.info("Shutting down WorldCereal India Backend.")


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Unified Production API for WorldCereal India Platform",
    lifespan=lifespan,
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["Health"])
def health_check() -> Dict[str, Any]:
    """Returns system status, active models, and paths."""
    return {
        "status": "healthy",
        "version": settings.VERSION,
        "models": {
            "catboost_ready": catboost_service.is_ready,
            "catboost_model_path": str(settings.CATBOOST_MODEL_PATH),
            "sam2_checkpoint_exists": settings.SAM2_CHECKPOINT.exists(),
        },
        "data": {
            "data_dir_exists": settings.DATA_DIR.exists(),
            "sample_tiff_exists": settings.SAMPLE_TIFF_PATH.exists(),
        },
    }


# Include Routers with standard /api prefix
app.include_router(boundaries.router, prefix=settings.API_PREFIX)
app.include_router(imagery.router, prefix=settings.API_PREFIX)
app.include_router(segmentation.router, prefix=settings.API_PREFIX)
app.include_router(classification.router, prefix=settings.API_PREFIX)

# Also mount at root for direct legacy endpoint compatibility
app.include_router(boundaries.router)
app.include_router(imagery.router)
app.include_router(segmentation.router)
app.include_router(classification.router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
