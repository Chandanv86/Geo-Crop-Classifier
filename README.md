# WorldCereal India — Field-Level Crop Intelligence Platform

> **SAM2 segmentation + WorldCereal (Presto + CatBoost) classification for Indian agriculture**
>
> State → District → Village → Field-click → SAM2 boundary detection → CatBoost crop classification

[![DagsHub](https://img.shields.io/badge/DagsHub-Experiments-blue)](https://dagshub.com/Chandanv86/SAM2_WorldCereal_Prediction_Pipeline)

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Architecture](#architecture)
3. [Prerequisites](#prerequisites)
4. [Setup (Clone to Running)](#setup-clone-to-running)
5. [Running the Platform](#running-the-platform)
6. [ML Training & Experiments](#ml-training--experiments)
7. [Running Tests](#running-tests)
8. [Project Structure](#project-structure)
9. [DagsHub & DVC (Data/Model Versioning)](#dagshub--dvc-datamodel-versioning)
10. [Known Gaps](#known-gaps)
11. [License / Attribution](#license--attribution)

---

## Project Overview

This platform provides **field-level crop type prediction** across Indian states by combining:

- **SAM2** (Segment Anything Model 2) for high-resolution field boundary segmentation
- **CatBoost** classifier trained on vegetation/soil indices for crop type prediction
- **4-tier fallback chain**: SAM2 → FTW → Classical CV (SLIC) → Manual polygon
- **Interactive drilldown UI**: Country → State → District → Village → Field

Supported crops: `wheat`, `rice`, `mustard`, `sugarcane`, `cotton`, `bare_soil`

---

## Architecture

```
Frontend (React + Vite + Leaflet)
       ↓ REST API
Backend (FastAPI — unified)
  ├── Boundary Service   → State/District/Village GeoJSON
  ├── Imagery Service    → ESRI Wayback / Bhuvan / Sentinel-2
  ├── Segmentation       → SAM2 / Classical CV field boundaries
  └── Classification     → CatBoost crop prediction (24 features)
```

---

## Prerequisites

| Tool | Version | Required For |
|---|---|---|
| **Python** | 3.10 – 3.12 | Backend, ML training |
| **Node.js** | 18+ | Frontend |
| **Git** | 2.30+ | Version control |
| **DVC** | 3.55+ | Data/model versioning |

Optional:
- **Docker + Docker Compose** — for containerized deployment
- **CUDA-capable GPU** — for SAM2 inference (strongly recommended)

---

## Setup (Clone to Running)

### 1. Clone the repository

```bash
git clone https://dagshub.com/Chandanv86/SAM2_WorldCereal_Prediction_Pipeline.git
cd SAM2_WorldCereal_Prediction_Pipeline
```

### 2. Pull data and models from DagsHub (via DVC)

```bash
# Install DVC if not installed
pip install dvc[s3]

# Pull all DVC-tracked files (models + reference data)
dvc pull
```

This downloads:
- `models/sam2/sam2.1_hiera_large.pt` (~856 MB) — SAM2 checkpoint
- `models/catboost/best_model.cbm` (~0.6 MB) — trained CatBoost model
- `ml_training/reference_data/` — training parquets + satellite tiles
- Test fixtures (`tests/hasanganj_sample.tif`)

### 3. Set up Python environment

```bash
# Create and activate virtual environment
python -m venv .venv

# Windows
.\.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 4. Set up environment variables

```bash
# Copy the example and fill in YOUR credentials
cp .env.example .env
```

Edit `.env` and fill in:
- `DAGSHUB_TOKEN` — from https://dagshub.com/user/settings/tokens
- `CDSE_CLIENT_ID` / `CDSE_CLIENT_SECRET` — from https://dataspace.copernicus.eu (free account)
- `BHUVAN_USERNAME` / `BHUVAN_PASSWORD` — from https://bhuvan.nrsc.gov.in (optional)

### 5. Set up the frontend

```bash
cd frontend
npm install
cd ..
```

### 6. (Optional) SAM2 with GPU

```bash
# Install PyTorch with CUDA support
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Or CPU-only
pip install torch torchvision
```

---

## Running the Platform

### Backend (FastAPI)

```bash
# Option A: Using the batch script (Windows)
.\run_backend.bat

# Option B: Direct command
.\.venv\Scripts\uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

- API Docs (Swagger): http://localhost:8000/docs
- Health check: http://localhost:8000/health

### Frontend (React + Vite)

```bash
# Option A: Using the batch script (Windows)
.\run_frontend.bat

# Option B: Direct command
cd frontend && npm run dev
```

- UI: http://localhost:5173

### Docker Compose (All services)

```bash
cd infra
docker compose up --build
```

---

## ML Training & Experiments

All ML experiments are tracked via **DagsHub + MLflow**.

```bash
cd ml_training

# Install ML-specific dependencies
pip install -r requirements.txt

# Run individual experiments (each logs to DagsHub/MLflow)
python experiments/exp1_baseline_global_model.py
python experiments/exp2_catboost_india_scratch.py
python experiments/exp3_catboost_india_finetune.py
python experiments/exp4_hyperparam_sweep_depth.py
python experiments/exp5_hyperparam_sweep_lr_iterations.py
python experiments/exp6_class_imbalance_handling.py
python experiments/exp7_feature_ablation.py
python experiments/exp8_regional_spatial_cv.py
python experiments/exp9_temporal_robustness.py
python experiments/exp10_ordered_vs_plain_boosting.py
python experiments/exp11_soil_aware_retraining.py
python experiments/exp12_real_data_retraining.py

# Run all experiments at once (PowerShell)
.\run_all_experiments.ps1

# Select the best model and save to models/catboost/
python select_best_model.py

# Retrain with soil features
python retrain_catboost_with_soil.py
```

View experiment results at: https://dagshub.com/Chandanv86/SAM2_WorldCereal_Prediction_Pipeline.mlflow

---

## Running Tests

```bash
# Install test dependencies
pip install pytest numpy geopandas shapely scikit-learn scikit-image

# Run all tests
pytest tests/ -v

# Run specific test suites
pytest tests/services/ -v          # Service unit tests
pytest tests/ml/ -v                # ML experiment tests
pytest tests/test_end_to_end_vision.py -v  # E2E segmentation test
```

---

## Project Structure

```
.
├── backend/                        # Unified FastAPI backend (production architecture)
│   ├── main.py                     # App entry point — mounts all routers
│   ├── config.py                   # Pydantic settings (loads .env)
│   ├── routers/                    # API route handlers
│   │   ├── boundaries.py           # State/District/Village drill-down endpoints
│   │   ├── classification.py       # CatBoost crop prediction endpoint
│   │   ├── imagery.py              # Satellite imagery tile endpoint
│   │   └── segmentation.py         # SAM2/CV field segmentation endpoint
│   └── services/                   # Business logic layer
│       ├── boundary_service.py     # GeoJSON loading + spatial queries
│       ├── catboost_service.py     # CatBoost inference + feature extraction
│       ├── imagery_service.py      # Imagery fetching + caching
│       ├── segmentation_service.py # SAM2 + Classical CV segmentation
│       └── vision_segmentation.py  # Computer vision segmentation (OpenCV/SLIC)
│
├── frontend/                       # React + Vite + Leaflet interactive map UI
│   ├── src/
│   │   ├── App.jsx                 # Root component
│   │   ├── main.jsx                # Entry point
│   │   ├── components/             # Map, Sidebar, Selectors, Editors
│   │   ├── api/client.js           # Backend API client
│   │   └── state/appStore.js       # Zustand state management
│   └── package.json
│
├── services/                       # Microservices (Docker-based)
│   ├── boundary_service/           # State/district/village GeoJSON service
│   ├── imagery_service/            # ESRI/Bhuvan/Sentinel-2 imagery clients
│   ├── segmentation_service/       # SAM2 + FTW + Classical CV segmentation
│   ├── worldcereal_service/        # Presto + CatBoost classification
│   └── orchestrator/               # Celery workflow orchestration
│
├── ml_training/                    # ML experiment pipeline
│   ├── experiments/                # 12 CatBoost experiment scripts
│   ├── evaluation/                 # Metrics + evaluation utilities
│   ├── reference_data/             # Training data (DVC-tracked)
│   ├── dagshub_config.py           # DagsHub/MLflow tracking setup
│   ├── select_best_model.py        # Auto-select best experiment model
│   └── retrain_catboost_with_soil.py
│
├── models/                         # Model checkpoints (DVC-tracked)
│   ├── catboost/best_model.cbm     # Trained CatBoost classifier
│   └── sam2/sam2.1_hiera_large.pt  # SAM2 checkpoint (~856MB)
│
├── infra/                          # Infrastructure configs
│   ├── docker-compose.yml          # Local dev stack
│   ├── k8s/                        # Kubernetes manifests (sketch)
│   └── terraform/                  # Terraform config (placeholder)
│
├── scripts/                        # Dev utilities and data processing
├── tests/                          # Unit + integration tests
├── docs/                           # Architecture docs, specs, experiment results
│
├── .env.example                    # Environment template (copy to .env)
├── .gitignore                      # Git exclusions
├── .dvc/                           # DVC configuration
├── requirements.txt                # Python dependencies
├── run_backend.bat                 # Windows: start backend
├── run_frontend.bat                # Windows: start frontend
└── setup_environment.bat           # Windows: bootstrap dev environment
```

---

## DagsHub & DVC (Data/Model Versioning)

Large files (model checkpoints, satellite tiles, training data) are **NOT** stored in Git.
They are version-controlled using **DVC** with **DagsHub Storage** as the remote.

### How it works

```
Git tracks:  code, configs, .dvc pointer files
DVC tracks:  .cbm, .pt, .tif, .parquet → stored on DagsHub Storage
```

### Key commands

```bash
# Pull all data/models after cloning
dvc pull

# Check what's tracked by DVC
dvc status

# After training a new model, track it
dvc add models/catboost/best_model.cbm
git add models/catboost/best_model.cbm.dvc models/catboost/.gitignore
git commit -m "Update CatBoost model"
dvc push
git push
```

---

## Known Gaps

> For the full gap analysis, see [`docs/PLAN.md`](docs/PLAN.md).

| # | Gap | Status |
|---|---|---|
| 1 | Boundary data (village-level GeoJSON) | Partial — Haryana districts + some villages available |
| 2 | Vector tiles (tippecanoe/Martin) | Not implemented — uses raw GeoJSON |
| 3 | ESRI Wayback licensing | Unresolved — gated by `USE_ESRI_WAYBACK=false` |
| 4 | Bhuvan imagery client | Interface stub only |
| 5 | SAM2 checkpoint + GPU | ✅ Checkpoint downloadable; GPU recommended |
| 6 | FTW fallback (Tier 2) | Not implemented |
| 7 | openEO async + ERA5/DEM | Synchronous only |
| 8 | Band-stacking preprocessing | ✅ Fallback feature extractor implemented |
| 9 | Presto model | ✅ Handcrafted fallback extractor implemented |
| 10 | CatBoost `.cbm` model | ✅ Trained via experiments pipeline |
| 11 | Orchestrator (Celery vs Temporal) | Celery (sufficient for now) |
| 12 | India ground-truth data | ✅ Synthetic reference data generated |
| 13 | Production infra | Sketched, not hardened |
| 14 | PolygonEditor map binding | Stub |

---

## License / Attribution

This project references but does not bundle:
- **SAM2** (Meta AI, Apache 2.0)
- **FTW baselines** (Fields of The World)
- **Presto/WorldCereal** (ESA/NASA Harvest)
- **CatBoost** (Apache 2.0)
- Government/ISRO/ESA open data sources

> **ESRI World Imagery is NOT open** — see Gap #3.
