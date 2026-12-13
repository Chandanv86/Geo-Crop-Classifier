import os
from pathlib import Path

# Configure PROJ library to use pyproj bundled data directory to avoid conflict with external PostGIS PROJ.db
try:
    import pyproj
    _proj_dir = pyproj.datadir.get_data_dir()
    os.environ["PROJ_DATA"] = _proj_dir
    os.environ["PROJ_LIB"] = _proj_dir
except Exception:
    pass

from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):
    PROJECT_NAME: str = "WorldCereal India Platform API"
    VERSION: str = "1.0.0"
    API_PREFIX: str = "/api"
    
    # Paths
    PROJECT_ROOT: Path = PROJECT_ROOT
    DATA_DIR: Path = PROJECT_ROOT / "services" / "boundary_service" / "data"
    MODELS_DIR: Path = PROJECT_ROOT / "models"
    SAM2_CHECKPOINT: Path = PROJECT_ROOT / "models" / "sam2" / "sam2.1_hiera_large.pt"
    SAMPLE_TIFF_PATH: Path = PROJECT_ROOT / "models" / "sam2" / "karnal_short.tif"
    IMAGERY_CACHE_DIR: Path = PROJECT_ROOT / ".cache" / "imagery"
    
    # Season crop model (services/worldcereal_service, POST /classify-crop); /api/classify-field forwards there.
    WORLDCEREAL_SERVICE_URL: str = "http://localhost:8004"

    # Settings & Feature flags
    USE_ESRI_WAYBACK: bool = False
    CORS_ORIGINS: list[str] = ["*"]
    
    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()

# Ensure cache directories exist
settings.IMAGERY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
