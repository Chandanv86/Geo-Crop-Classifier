# WorldCereal India — Field-Level Crop Intelligence Platform

> **SAM 2.1 field boundaries + a season crop-type model (TempCNN on Sentinel-1/2 time series) for Indian agriculture**
>
> State → District → Tehsil → Village → click a field → SAM 2.1 boundary → rabi / kharif crop type with confidence

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Architecture](#architecture)
3. [Setup](#setup)
4. [Running the Platform](#running-the-platform)
5. [The Crop Model Pipeline](#the-crop-model-pipeline)
6. [Running Tests](#running-tests)
7. [Project Structure](#project-structure)
8. [DVC (Model Versioning)](#dvc-model-versioning)
9. [Known Limitations](#known-limitations)
10. [License / Attribution](#license--attribution)

---

## Project Overview

- **Field boundaries:** SAM 2.1 on high-resolution imagery, with a fallback chain
  (SAM 2.1 → classical CV → manual polygon).
- **Crop type per field and season:** a **TempCNN** (1-D CNN over time) trained on **public field labels**
  (WorldCereal Reference Data Module, AgriFieldNet India, CropHarvest). For each field it uses
  27 ten-day steps ("dekads") of Sentinel-2 bands and indices, Sentinel-1 VV/VH radar and weather.
- **Honest output:** top-3 crops, a confidence score, and an "uncertain" flag below a threshold chosen
  for 90 % precision.
- **Drill-down UI:** Country → State → District → Tehsil → Village → Field.

Rabi classes: wheat, mustard, pulses (gram + lentil), berseem, potato, sugarcane, vegetable, maize,
cotton, rice, fallow, non-crop, other. Kharif classes: rice, cotton, maize, millets (sorghum + millet),
sesame, sugarcane, vegetable, potato, fallow, non-crop.

Results on unseen 1° grid cells (block cross-validation, final run):

| Season | macro-F1 | accuracy | confident predictions (p ≥ 0.8) |
|---|---|---|---|
| Rabi | 0.572 | 0.719 | 38 % of fields, 93.7 % correct |
| Kharif | 0.587 | 0.617 | 48 % of fields, 85.8 % correct |

Why the scores are what they are, with measured effect sizes: `docs/RETRAINING_PIPELINE_JOURNAL.md` §13–14.

---

## Architecture

```
Frontend (Vite + MapLibre GL)
       ↓ REST
Backend (FastAPI, :8000)
  ├── Boundaries      → State / District / Tehsil / Village GeoJSON
  ├── Imagery         → high-resolution chips (ESRI Wayback / Sentinel-2 fallback)
  ├── Segmentation    → SAM 2.1 / classical CV field boundaries
  └── Classification  → forwards to the crop service ↓

Crop service (services/worldcereal_service, :8004)
  field polygon + season
   → CDSE openEO: Sentinel-2 dekad medians (SCL cloud mask) + Sentinel-1 VV/VH
   → Open-Meteo daily weather → dekad GDD / rain / hot days
   → the training preprocessing itself (scripts/training/common.py)
   → TempCNN → top-3, confidence, uncertain flag, NDVI curve
```

---

## Setup

```bash
git clone <repo-url>
cd worldcereal-india-platform
pip install "dvc[s3]" && dvc pull          # SAM 2.1 checkpoint, sample rasters
python -m venv .venv
.\.venv\Scripts\activate                    # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
cp .env.example .env                         # then fill in your credentials
cd frontend && npm install && cd ..
```

Credentials in `.env`:
- `CDSE_CLIENT_ID` / `CDSE_CLIENT_SECRET`: free account at https://dataspace.copernicus.eu
  (needed for the crop model's satellite time series).
- `WORLDCEREAL_SERVICE_URL=http://localhost:8004`: where the backend finds the crop service.

The crop model weights are `models/crop/tempcnn_rabi.pt` and `models/crop/tempcnn_kharif.pt`.

---

## Running the Platform

```bash
.\run_crop_service.bat      # crop service on :8004  (reads .env)
.\run_backend.bat           # backend on :8000      → http://localhost:8000/docs
.\run_frontend.bat          # UI on :5173
```

Or all services with Docker: `cd infra && docker compose up --build`.

Direct call to the crop service:

```bash
curl -X POST http://localhost:8004/classify-crop -H "Content-Type: application/json" \
  -d '{"field_geometry": {"type":"Polygon","coordinates":[[[76.99,29.69],[77.0,29.69],[77.0,29.70],[76.99,29.70],[76.99,29.69]]]}, "year": 2025, "season": "auto"}'
```

The first request for a field runs an openEO job (minutes); repeats come from `.cache/worldcereal`.

---

## The Crop Model Pipeline

Full step-by-step log with numbers: **`docs/RETRAINING_PIPELINE_JOURNAL.md`**.

| Step | Code |
|---|---|
| 1. Public labels (WorldCereal RDM, AgriFieldNet, CropHarvest) | `scripts/datasets/fetch_worldcereal_rdm.py`, `build_agrifieldnet_fields.py` |
| 2. One legend, seasons, time windows (22,036 samples) | `scripts/datasets/harmonize_labels.py` |
| 3. Sentinel-1/2 dekad time series from CDSE openEO (20,621 samples) | `scripts/datasets/extract_timeseries_openeo.py` |
| 4. Weather (Open-Meteo + NASA POWER) | `scripts/datasets/fetch_meteo_*.py` |
| 5. Assemble one long table | `scripts/datasets/assemble_timeseries.py` |
| 6. Cleaning, gap filling, the class plan | `scripts/training/common.py` |
| 7. Features (phenology, peak-aligned, weather) and EDA | `scripts/training/features.py`, `eda.py` |
| 8. Feature selection and leakage tests | `scripts/training/select_features.py` |
| 9. Models: CatBoost, Presto + CatBoost (WorldCereal recipe), TempCNN, Transformer | `train_catboost.py`, `presto_embed.py`, `train_temporal.py`, `temporal_nets.py` |
| 10. Comparison, ensemble, unknown threshold | `scripts/training/compare.py` |
| 11. GPU training run | `notebooks/02_colab_training_pipeline.ipynb` (run 2, prepared: `03_colab_run2.ipynb`) |
| 12. Serving | `services/worldcereal_service/crop_model.py`, `app.py` |

Evaluation is **spatial**: folds are whole 1° grid cells, so no field is tested next to its training
neighbours. A leave-one-dataset-out check is also reported.

---

## Running Tests

```bash
pytest tests/ -v
```

See `tests/README.md` for what each file covers.

---

## Project Structure

```
.
├── backend/                     FastAPI backend (boundaries, imagery, segmentation, classification proxy)
├── frontend/                    Vite + MapLibre GL drill-down map UI
├── services/
│   ├── worldcereal_service/     crop service: crop_model.py (TempCNN serving), app.py, data_fetch.py (CDSE login),
│   │                            presto_inference.py + presto_vendor/ (Presto, for the model comparison only)
│   ├── segmentation_service/    SAM 2.1 + classical CV runners, polygon post-processing
│   ├── boundary_service/        boundary GeoJSON service
│   ├── imagery_service/         imagery clients
│   └── orchestrator/            Celery workflow
├── scripts/
│   ├── datasets/                label collection, CDSE extraction, weather, assembly
│   ├── training/                preprocessing, features, EDA, selection, training, comparison
│   └── build_india_boundaries.py, download_adm3.py, split_adm3_by_district.py, download_presto_weights.py
├── notebooks/                   01 experiment walkthrough, 02 Colab GPU run, 03 Colab run 2 (prepared)
├── models/                      crop/ (TempCNN), sam2/ (checkpoint, sample tiles), presto/
├── tests/                       unit tests
├── docs/RETRAINING_PIPELINE_JOURNAL.md
├── infra/                       docker-compose, k8s and terraform sketches
└── run_backend.bat, run_crop_service.bat, run_frontend.bat, setup_environment.bat
```

---

## DVC (Model Versioning)

Large files (checkpoints, rasters) are not in Git; DVC keeps pointer files.

```bash
dvc pull                                      # after cloning
dvc add models/crop/tempcnn_rabi.pt models/crop/tempcnn_kharif.pt   # after retraining
git add models/crop/*.dvc && git commit -m "Update crop models" && dvc push
```

---

## Known Limitations

| Area | Status |
|---|---|
| Kharif training data | Mostly Pakistan (India: 128 samples, all rice); treat kharif outside rice belts with care |
| Look-alike crops | Gram/lentil and sorghum/millet are reported as groups (pulses, millets) |
| Tiny fields | Fields under ~0.1 ha mix with neighbours at 10 m; confidence is lower |
| Crop requests | Synchronous; first request per field waits for an openEO job |
| Field boundaries | No ground-truth evaluation of SAM 2.1 boundaries yet |
| ESRI imagery | Licence unresolved, gated by `USE_ESRI_WAYBACK=false` |

---

## License / Attribution

Uses but does not bundle: **SAM 2.1** (Meta AI, Apache 2.0), **Presto** (NASA Harvest, MIT),
**WorldCereal Reference Data** (ESA), **AgriFieldNet** (Radiant Earth), **CropHarvest**,
Copernicus Sentinel data (CDSE), Open-Meteo and NASA POWER weather.
