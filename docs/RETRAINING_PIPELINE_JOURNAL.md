# Retraining Pipeline Journal: from public labels to a crop-type model

> **What this file is.** A running log of how the crop-type model is being retrained on public academic
> data: where the data comes from, how the satellite time series were fetched from CDSE, how they are
> cleaned, which features are built and why, how the models are trained, evaluated and compared, and every
> problem hit on the way with its fix. It is written step by step **in the order the work actually happens**,
> and every step points to the exact code.
>
> **Who reads it.** (1) The project owner, preparing to explain this work in an interview. (2) Later, an
> LLM (ChatGPT) that will turn it into a low-level → high-level teaching file. So every step has a
> "Before this, you need to know" box, the maths written out, code references as `path:line`, real numbers
> from real runs, and honest notes on what went wrong.
>
> **How it is kept.** Updated after each stage. Sections marked **⏳ PENDING** are not done yet and will be
> filled with real results. Numbers are never invented: if a number is an estimate, it says so.
>
> **Relation to the master guide.** `PROJECT_INTERVIEW_MASTER_GUIDE.md` describes the original platform
> (SAM 2.1 boundaries, Presto + CatBoost inference). This journal covers the *retraining* track that
> started in December 2026 to reduce misclassifications (see master guide Part 10 and Part 14b).

---

## Status board

| # | Stage | Status | Main code |
|---|---|---|---|
| 1 | Collect public labels | ✅ done | `scripts/datasets/fetch_worldcereal_rdm.py`, `build_agrifieldnet_fields.py` |
| 2 | Harmonise labels, seasons, windows | ✅ done (22,036 samples) | `scripts/datasets/harmonize_labels.py` |
| 3 | Season check for AgriFieldNet | ✅ done (rabi 2021-22) | test run, see §3.4 |
| 4 | Satellite time series from CDSE (openEO) | ✅ done: 125/146 jobs, 20,621 samples (21 jobs failed for good, §3.10–3.11) | `scripts/datasets/extract_timeseries_openeo.py` |
| 5 | Weather (Open-Meteo + NASA POWER) | ✅ done (2,436 / 2,436 cell-windows) | `fetch_meteo_openmeteo.py`, `fetch_meteo_nasapower.py` |
| 6 | Assemble CSVs → one table | ✅ done: 555,165 rows, 20,621 samples | `scripts/datasets/assemble_timeseries.py` |
| 7 | Preprocessing | ✅ code ready + tested | `scripts/training/common.py` |
| 8 | Feature engineering | ✅ done: 20,617 samples × 727 features | `scripts/training/features.py` |
| 9 | EDA | ✅ done on full data (§8.1); class decisions ✅ (§9) | `scripts/training/eda.py` |
| 10 | Feature selection | ✅ done on Colab (run 1): K = 100 kept, no gain over all features (§10) | `select_features.py` |
| 11 | CatBoost training (spatial CV) | ✅ done (run 1): best rabi 0.514, kharif 0.520 macro-F1 (§11) | `scripts/training/train_catboost.py` |
| 12 | Deep temporal models (TempCNN / Transformer) | ✅ done (run 1): **TempCNN best**, rabi 0.572, kharif 0.587 (§12) | `scripts/training/train_temporal.py` |
| 13 | Evaluation + model comparison | ✅ done (run 1), incl. source CV and per-country breakdown (§13) | `compare.py`, `presto_embed.py` |
| 14 | Integration into the inference service | ✅ done: TempCNN served end to end, train–serve parity 300/300, 7 tests pass (§14) | `services/worldcereal_service/crop_model.py`, `app.py` |
| — | Experiment notebook | ✅ built and executed on test data | `notebooks/01_crop_training_catboost.ipynb` |
| — | Colab GPU notebook (cleaning → evaluation, E1–E8) | ✅ run end to end (run 1, 2026-12-13); results in `external_data/results/colab_run1/` | `notebooks/02_colab_training_pipeline.ipynb` |
| — | Run 2 (plan v2, §13.5) | ✅ code + notebook ready and smoke-tested; **not run: owner declared run 1 final (2026-12-13)** | `notebooks/03_colab_run2.ipynb`, `clean_labels.py` |

---

## 0. The big picture in one diagram

```
 PUBLIC LABELS                          SATELLITE + WEATHER                     MODEL
 ─────────────                          ───────────────────                     ─────
 WorldCereal RDM (API, GeoParquet) ┐
 AgriFieldNet chips (AWS, rasters) ├─► harmonize_labels.py ─► labels_harmonized.parquet (22,036 samples:
 CropHarvest (Zenodo, GeoJSON)     ┘    (one legend, season,     sample_id, label, season, year,
                                         window, caps)            window_start/end, geometry)
                                                    │
                       ┌────────────────────────────┼─────────────────────────────┐
                       ▼                                                          ▼
     extract_timeseries_openeo.py  (CDSE openEO batch jobs)        fetch_meteo_openmeteo.py + fetch_meteo_nasapower.py
     S2 L2A 10 bands + SCL mask, S1 VV/VH sigma0, DEM               daily Tmax/Tmin/Tmean/rain per 0.1° cell
     → mean per field per dekad → one CSV per cluster               → meteo_daily.parquet
                       │                                                          │
                       ▼                                                          │
     assemble_timeseries.py → timeseries_long.parquet                             │
                       │                                                          │
                       ▼                                                          ▼
     common.py: clean → indices → (N, 27, C) cube → gap-fill → smooth ──► features.py: per-dekad values, stats,
                                                                          phenology, radar, GDD/rain
                                                                          → features.parquet + cube.npz
                       ┌──────────────────────────────┬───────────────────────────┐
                       ▼                              ▼                           ▼
                    eda.py                  train_catboost.py             train_temporal.py
              plots + summary.md       spatial CV, OOF metrics,      TempCNN / Transformer,
                                       unknown threshold, model.cbm  spatial split, model.pt
```

**One sentence:** for each labelled field we fetch ~9 months of satellite observations (every 10 days),
turn that "movie" into numbers that describe how the field greened up, peaked and was harvested, and teach
a classifier which crop produces which movie.

---

## 1. Collecting public labels (no field survey)

> **Before this, you need to know:**
> - What a **label** is in supervised learning (a known answer for one example).
> - **Point vs polygon** samples: a GPS point inside a field vs the field boundary.
> - **GeoParquet / GeoJSON** (tables with a geometry column), **CRS** (EPSG:4326 = lon/lat degrees).
> - **Licences**: CC-BY (use with credit), CC-BY-SA (share-alike); "Other" = do not train on it.

**Decision:** no field survey is possible, so only open data is used. No logins were needed for any source.

| Source | What it is | Licence | Used for |
|---|---|---|---|
| **WorldCereal Reference Data Module (RDM)** | IIASA-hosted public API; each collection has a `GeoParquetDownloadUrl` | CC-BY (Nepal set "Other" → excluded) | Pakistan rabi + kharif points (2023), India CGIAR points (2018), Sri Lanka polygons (2021), global validation polygons (2021/22) |
| **AgriFieldNet** (Radiant MLHub / AWS) | 1,217 chips, 256×256 px at 10 m, UP/Bihar/Odisha/Rajasthan, field-ID + crop rasters | CC-BY-4.0 | 5,551 Indian fields, 13 crops |
| **CropHarvest** (Zenodo 10251170) | global crop / non-crop points | CC-BY-SA-4.0 | India **non-crop** points only (its India crop points carry no crop type) |

### 1.1 RDM download — `scripts/datasets/fetch_worldcereal_rdm.py`
- `API = "https://ewoc-rdm-api.iiasa.ac.at"` (`fetch_worldcereal_rdm.py:22`), list of collections at `:26`.
- For each collection: read its metadata, download the GeoParquet, save to `external_data/rdm/`.
- Labels use the WorldCereal hierarchical legend (codes like `11-01-01-000-1`); the legend CSV
  (`;`-separated, UTF-8 with BOM) is downloaded too and used in step 2 to turn codes into names.

### 1.2 AgriFieldNet fields — `scripts/datasets/build_agrifieldnet_fields.py`
- Each training chip has a `field_ids` raster and a `raster_labels` raster. The script **vectorises**
  pixels by field ID (raster → polygon), reprojects UTM → WGS84, and **merges a field split across two
  chips** into one polygon. Crop code map at `build_agrifieldnet_fields.py:26`.
- Result: **5,551 fields**, median **23 px ≈ 0.23 ha** (tiny fields, important later).
  wheat 2031, fallow 1641, mustard 990, maize 293, sugarcane 163, rice 129, lentil 103, gram 59,
  garlic 48, potato 41, green pea 23, berseem 16, coriander 14.
- Why not use the chip images themselves? They are **one date only**, stored as uint8 (that is why they
  look black in a viewer: values ~27–86 out of 255). A single date cannot separate crops reliably; we need
  the whole season, so only the **field polygons and labels** are reused and fresh time series are fetched.

---

## 2. Harmonising labels — `scripts/datasets/harmonize_labels.py`

> **Before this, you need to know:**
> - **Rabi** (winter: wheat, mustard, gram, lentil; sown Oct–Dec, harvested Mar–May) vs **kharif**
>   (monsoon: rice, cotton, maize, millets; sown Jun–Jul, harvested Sep–Nov).
> - **Class imbalance**: some classes have far more samples than others.

**What it does, in order:**
1. **One legend.** `EWOC_MAP` (`harmonize_labels.py:31`) maps WorldCereal names to our 17 labels; `AFN_MAP`
   (`:43`) does the same for AgriFieldNet. Final labels: wheat, mustard, gram, lentil, berseem, sugarcane,
   maize, rice, cotton, potato, sesame, sorghum, millet, vegetable, pea, fallow, non_crop.
2. **Season + year** per sample. Year = **harvest year**. RDM sets have a known season; for the global
   validation set the season is derived from `valid_time` (May–Nov → kharif) (`:94-97`).
3. **Season window** (`windows()`, `:49`): the time span to fetch imagery for.
   - rabi of year Y: **(Y−1)-09-01 → Y-06-01**
   - kharif of year Y: **Y-04-01 → (Y+1)-01-01**
   - Both are 9 months = **27 dekads** (dekad = 10-day step). Same length → same model input size.
4. **Cap the Pakistan surveys** at 800 per (source, season, label) (`cap()`, `:56`). Pakistan has ~14k points,
   which would swamp the Indian data and make the model "think Pakistani". The cap keeps points in **dense
   0.1° cells first**, so extraction jobs stay compact (cheaper).
5. Keep only samples inside a South-Asia bounding box (`:92`).

**Output:** `external_data/labels_harmonized.parquet`, **22,036 samples**, columns
`sample_id, source, label, season, year, window_start, window_end, geometry`.

---

## 3. Satellite time series from CDSE with openEO — `scripts/datasets/extract_timeseries_openeo.py`

This is the heaviest step. It is explained from the bottom up.

> **Before this, you need to know:**
> - **Sentinel-2 L2A**: optical satellite, 10 bands used here — B02 blue, B03 green, B04 red, B05/B06/B07
>   red-edge, B08 NIR, B8A narrow NIR, B11/B12 short-wave infrared (SWIR). 10–20 m pixels, every ~5 days,
>   **blocked by clouds**. L2A = surface reflectance (atmosphere corrected), stored as reflectance × 10,000.
> - **SCL** (Scene Classification Layer): a per-pixel class from ESA (cloud, shadow, snow, water, vegetation…).
> - **Sentinel-1 GRD**: radar, bands **VV** and **VH** (send vertical, receive vertical / horizontal).
>   Sees through clouds. **σ⁰ (sigma-nought)** = backscatter normalised per unit area. VH is sensitive to
>   leafy canopy volume; very low VH = smooth water (flooded rice paddies).
> - **DEM**: elevation model (Copernicus 30 m).
> - **CDSE** = Copernicus Data Space Ecosystem (ESA's free data platform). **openEO** = a standard API
>   where you describe the processing as a graph and the **server** runs it next to the data.
> - **Data cube**: array with dimensions (x, y, time, band).
> - **OAuth2 client credentials**: machine login with a client ID + secret.

### 3.1 Why server-side (openEO) and not downloading images
Downloading full Sentinel tiles for 22k fields over 9 months would be terabytes. openEO lets us say
"for each polygon, give me the mean value per band per 10 days" and only a small CSV comes back.

### 3.2 Login — `connect()` (`extract_timeseries_openeo.py:46`)
- Reads `CDSE_CLIENT_ID` / `CDSE_CLIENT_SECRET` from the repo's `.env` (loaded at `:39`, from the repo root
  so it works from any working directory) and calls `authenticate_oidc_client_credentials`.
- Tokens expire; the openEO client refreshes them automatically (seen in the log as
  `Obtained new access token … Reason: OIDC access token expired`).

### 3.3 The processing graph — `build_cube()` (`:55`)
Step by step, exactly as the code builds it:

1. **Load Sentinel-2** for the cluster's bounding box and season window, 10 bands + SCL,
   scenes with ≤95 % cloud (`:56`).
2. **Cloud mask** (`:58-62`): pixel is invalid if SCL ∈ {0 no-data, 1 saturated, 3 cloud shadow,
   8 cloud medium, 9 cloud high, 10 thin cirrus, 11 snow} (`SCL_INVALID`, `:42`). `mask(invalid)` sets them to no-data.
3. **Dekad composite** (`:62`): `aggregate_temporal_period(period="dekad", reducer="median")`. All clear
   observations inside each 10-day period are reduced to the **median** (robust to leftover haze).
   Result: ≤27 time steps; a step is empty if every observation in it was cloudy.
4. **Load Sentinel-1** VV/VH (`:64`), convert to **σ⁰ with ellipsoid correction**
   (`sar_backscatter(coefficient="sigma0-ellipsoid")`), **mean** per dekad, and **resample onto the S2 10 m
   grid** so both line up pixel by pixel. Merge into the same cube (`:68`).
5. **DEM** (`:70`): elevation, reduced over time (it is static), resampled to the S2 grid, merged.
6. (AGERA5 weather branch at `:75` exists but **AGERA5 is not available on CDSE** → always run with
   `--no-meteo`; weather comes from step 5 instead.)
7. **Per-field mean** (`submit()`, `:176`): `cube.aggregate_spatial(geometries=<FeatureCollection>, reducer="mean")`
   → for every polygon, for every dekad, the mean of each band over the pixels inside it.
8. **Batch job** with `out_format="CSV"`: rows = (date, feature_index, B02…B12, VV, VH, DEM).

**Maths of one output value:** for field *f*, dekad *d*, band *b*:
`value(f,d,b) = mean over pixels p in f of [ median over clear dates t in d of reflectance(p,t,b) ]`.

### 3.4 Season test: which year are the AgriFieldNet labels?
AgriFieldNet does not state the season. A test extraction (131 fields, rabi 2021-22 window) showed in March
2022 **wheat NDVI 0.71 vs fallow 0.35 vs mustard 0.43**, i.e. clear rabi crops at the right time. So AFN =
**rabi 2021-22** (harvest year 2022), set as default in `harmonize_labels.py:74`.

### 3.5 Turning 21k samples into jobs: clustering — `clusters()` (`:84`)
- One openEO job per **cluster** = samples in the same **1° grid cell** with the **same season window**
  (key like `81_27_2021-09_2022-06`, i.e. lon cell 81, lat cell 27, window Sep 2021–Jun 2022).
- Clusters bigger than `--max-per-job 400` are split into compact chunks (`_c00`, `_c01`…): samples are
  sorted along rows of 0.02° in a "snake" order so each chunk covers a small area.
- Clusters with < 5 samples are skipped in the main run (`--min-samples 5`): **146 jobs, 21,133 samples**;
  903 "sparse" samples left aside (see §3.9).
- Points are turned into 30 m squares (`--point-buffer-m 15`, square cap) so each covers ≥ 1 pixel.

### 3.6 Robust running
- **Resumable:** every job's state is logged in `<out>/_jobs.json` (job id, state, ordered `sample_ids`).
  A cluster with a finished CSV is skipped on rerun.
- **Re-attach:** jobs still running on CDSE from a previous run are re-attached instead of resubmitted
  (no double cost) (`:191`).
- **Atomic status writes** (`save_status()`, `:170`): write to a temp file then `os.replace`, so a crash
  mid-write cannot corrupt the resume log.
- **Parallelism:** `--parallel N` jobs at once. On the free tier only ~2–3 actually run; the rest queue.
- Output: `external_data/ts/full/<cluster>.csv` + `_jobs.json`; log in `external_data/ts/full_run.log`.

### 3.7 What it costs (measured, not guessed)
| Run | Samples | Credits | Input pixels | Time |
|---|---|---|---|---|
| test, 1° cell | 131 | **13** | 852 MP | 7.5 min |
| test, 0.25° cell | 368 | **9** | 901 MP | ~7 min |
| sparse test, 10° cell | 139 scattered | **202, then failed** | 512 MP | ~2 h |

**Lessons:**
- Cost is **not** proportional to the bounding-box area; the backend reads only image chunks near the
  geometries. There is a per-job floor of roughly 9–13 credits, so **fewer, fuller jobs** are cheaper:
  0.25° cells would have meant ~1,500 jobs (~15k credits); 1° + chunking gives 146 jobs.
- But **scattered** samples in one huge job are very expensive and unstable (each point needs its own
  tiles for the whole season). Do not do that.

### 3.8 Problems hit and fixes
| Problem | Cause | Fix |
|---|---|---|
| `413 Request Entity Too Large` | thousands of inline polygons (33-vertex circles) in one request | chunk to ≤400 samples; square point buffers (5 vertices); simplify 0.00002° (~2 m) |
| `TopologyException: side location conflict` (S1 load) | AgriFieldNet fields share edges; server-side union/reprojection fails on touching polygons | shrink every polygon inward by 1 m (`--inset-m`), snap to 1e-6°; 2,204 touching pairs → 0, ~90 % area kept. Clustering is computed **before** the inset so resumed runs map to the same sample sets (verified on 21 finished jobs) |
| `429 Too Many Requests` | too many concurrent jobs | parallel 5 → 3; failed submits are retried on the next run (no credits spent) |
| Spark task failures inside CDSE | transient backend errors | retried once on rerun |
| `NameResolutionError` | local internet/DNS drop | script keeps polling; resumes when the network returns |
| Gap 04:40–09:13 with no log | PC went to sleep | tip: disable Windows sleep for overnight runs |
| AGERA5 `CollectionNotFound` | not on CDSE | `--no-meteo`, weather from Open-Meteo / NASA POWER |
| Device-code login prompt | `.env` not found from a different working directory | load `.env` from the repo root |

### 3.9 Sparse samples — skipped (decided 2026-12-13)
903 samples sit in cells with < 5 samples: 763 CropHarvest non-crop points, ~125 global-validation fields
(83 rice, 21 sugarcane, 15 maize, 6 mustard), a few Pakistan points. A test grouping them into 10° cells
cost **202 credits and then failed** after ~2 h (scattered points each need their own tiles for the whole
season). **Decision: skip all sparse samples.** Non-crop is already ~1,800 in the main data, and kharif
rice comes from Sri Lanka and Pakistan (~1,300). Cost of the decision: 83 extra rice fields lost.

### 3.10 A job that fails without a message
`70_31_2022-09_2023-06_c00` (230 Pakistan rabi points, 70.6–71.0°E, 31.0–31.5°N) failed twice with an empty
error. Its job metadata shows **0 input pixels** and 0 Sentinel-1 backscatter input pixels, ending after
~1 min (5 credits each try). Cause unclear (backend). Not retried a third time: Pakistan rabi is already
well covered. Marked `error_final` in `_jobs.json` so restarts skip it.

### 3.11 Final extraction result
- **125 of 146 jobs finished, 20,621 samples.** Optical (S2) missing share after SCL masking: **10.6 %** of
  sample-dekads; radar (S1) **2.3 %**.
- **21 jobs failed for good** (`error_final` in `_jobs.json`):
  - 19 jobs with the **2016-09 → 2017-06** window (95 CropHarvest non-crop points) and `76_30_2017-09_2018-06`
    (**179 CGIAR India rabi-2018 points**): CDSE's Sentinel-1 `sar_backscatter` (Orfeo) crashes deterministically on
    some old S1 products (`s1backscatter_orfeo.py … process_product`). Retrying does not help.
  - `70_31_2022-09_2023-06_c00` (230 Pakistan points): §3.10.
- One job blocked by `429` was retried and finished.
- ⏳ Open question: extract the 179 CGIAR India points with Sentinel-2 only (radar missing → imputation could leak
  the source), or drop them. CGIAR India still contributes 582 wheat points.

---

## 4. Weather — `fetch_meteo_openmeteo.py` + `fetch_meteo_nasapower.py`

> **Before this, you need to know:**
> - **Reanalysis** (ERA5, MERRA-2): physics models fitted to past observations, giving gridded weather.
> - **GDD (growing degree days)**: heat accumulated by a crop. Daily `GDD = max(0, (Tmax + Tmin)/2 − Tbase)`,
>   summed over days. Crops reach growth stages after a roughly fixed GDD, not a fixed date.

1. **Open-Meteo Historical API** (ERA5/ERA5-Land, `fetch_meteo_openmeteo.py:24`): one request per
   (0.1° cell, season window) for daily Tmax, Tmin, Tmean, precipitation; raw JSON cached per request.
   2,436 cell-windows needed. **1,434 succeeded**, then the free **per-IP daily quota** ran out.
2. **NASA POWER** (MERRA-2, 0.5° × 0.625° grid, free, no key; `fetch_meteo_nasapower.py:31`) filled the
   other **1,002**. Because its grid is coarse, the 1,002 cells collapse to **593 requests** (~3.5 min).
   The script then merges both sources into `external_data/meteo/meteo_daily.parquet` with a
   `meteo_source` column.
3. **Cross-check at the same cells (3 cells):** GDD agreed within ~4–5 % (5642 vs 5914; 5300 vs 5511);
   a mountain cell disagreed strongly (2 vs 117) because a coarse grid averages elevations. **Rain disagreed
   a lot** (659 vs 1095 mm; 513 vs 222 mm): rain is local and the grid is coarse.
   **Consequence:** trust GDD features; treat rain features with suspicion. Since NASA data mostly covers
   AgriFieldNet / Sri Lanka / CropHarvest, rain could leak the *source* rather than the crop → check
   importance and drop `met_rain_*` if they rank high (see §10).

---

## 5. Assembling — `scripts/datasets/assemble_timeseries.py`
For each finished cluster: read its CSV, map `feature_index` → `sample_id` using the order stored in
`_jobs.json` (`assemble_timeseries.py:21`), join labels, concatenate. Output
`<ts_dir>/timeseries_long.parquet`: one row per (sample, dekad) with B02…B12, VV, VH, DEM, label,
season, source, year. Prints missing shares and class counts.

---

## 6. Preprocessing — `scripts/training/common.py`

> **Before this, you need to know:**
> - **Normalised difference**: `(a − b)/(a + b)`, a ratio in [−1, 1] that cancels overall brightness.
> - **Decibels**: `dB = 10·log10(linear)`; radar values span orders of magnitude, dB makes them additive.
> - **Linear interpolation**, **moving average**.

In order (`prepare()`, `common.py:143`):
1. `load_long()` (`:55`): read one or more long tables, drop duplicate (sample, date).
2. `clean_long()` (`:65`):
   - reflectance ÷ 10,000 → 0..1;
   - optical row rejected if any band ≤ 0 or > 1, or **blue B02 > 0.25** (cloud edges/haze that SCL missed);
   - radar kept only in (1e-5, 5) linear;
   - **relative time** `t = dekad(date) − dekad(window_start)` (`dekad_number()`, `:41`: `year·36 + (month−1)·3 + min((day−1)//10, 2)`), kept 0..26.
3. `add_indices()` (`:87`):
   - `NDVI = (B08 − B04)/(B08 + B04)` greenness;
   - `NDRE = (B8A − B05)/(B8A + B05)` red-edge chlorophyll, saturates later than NDVI in dense canopy;
   - `NDWI = (B03 − B08)/(B03 + B08)` open water (rice transplanting);
   - `LSWI = (B08 − B11)/(B08 + B11)` leaf/soil water;
   - `NBR = (B08 − B12)/(B08 + B12)` senescence, residue burning;
   - `EVI = 2.5(B08 − B04)/(B08 + 6B04 − 7.5B02 + 1)` greenness less sensitive to soil/atmosphere;
   - `VV_dB, VH_dB`, `VHVV_dB = VH_dB − VV_dB` (cross-pol ratio: canopy volume scattering),
     `RVI = 4VH/(VV + VH)` (radar vegetation index).
4. `to_cube()` (`:103`): long table → array **(N samples, 27 dekads, 20 channels)** with NaN for gaps.
5. Drop samples with < 4 cloud-free optical dekads (`min_s2_obs`).
6. `fill_gaps()` (`:115`): per sample and channel, **linear interpolation along time** across cloudy dekads;
   edges take the nearest value; an **observed mask** is kept (real vs filled).
7. If a channel is empty for a sample (e.g. no radar), fill with the per-dekad median of all samples.
8. `smooth()` (`:131`): 3-dekad centred moving average, used for the tabular features (not for the raw cube).

**Why the time axis is relative:** t=0 is Sep 1 for rabi and Apr 1 for kharif, so "t" means a different
calendar month per season → **one model per season**.

---

## 7. Feature engineering — `scripts/training/features.py`

> **Before this, you need to know:**
> - **Phenology**: the crop's life cycle as seen from space — emergence/green-up, peak, senescence, harvest.
> - **Tree models** (CatBoost) take a flat table, one row per sample; they cannot read a sequence directly.

`build()` (`features.py:137`) creates **~727 features** per sample:

| Group | Columns | Why |
|---|---|---|
| Per-dekad values | `<CH>_t00 … <CH>_t26` for all 20 channels | the full seasonal shape (when it greens, when it is harvested) |
| Season statistics | `<CH>_mean/std/min/max/p10/p90/tmax/tmin` | compact summary; `tmax` = dekad of the maximum |
| Phenology `ph_*` (`phenology()`, `:77`) | base (10th pct), peak, amplitude, green-up `ph_t_sos`, peak dekad, senescence `ph_t_eos`, length, integral, steepest rise/fall and when, number of peaks | crop calendars differ: wheat greens in Dec and is cut in Apr; mustard peaks earlier; sugarcane stays green |
| Radar `sar_*` (`sar_features()`, `:107`) | VH minimum and its dekad, VH rise after the minimum, VH range, VH/VV mean/max | rice: flooded field (very low VH) then fast canopy growth (VH rises) |
| Weather `met_*` (`met_features()`, `:119`) | GDD total, GDD at green-up, GDD at peak, GDD green-up→peak, rain total, rain in first 9 dekads (sowing), hot days (Tmax > 35 °C) | crop development runs on heat; base temperature 5 °C for rabi, 10 °C for kharif (`T_BASE`, `:38`) |
| Other | `dem`, `n_s2_obs` | elevation; data quality |

**Phenology maths (threshold method):** with smoothed NDVI series *v*,
`base = P10(v)`, `peak = max(v)`, `amp = peak − base`, threshold `θ = base + 0.5·amp`.
Green-up = first dekad of the run above θ that ends at the peak; senescence = last dekad above θ after the peak.

**Weather join:** each sample's 0.1° cell (same rule as the weather fetch, `cell_of`, `:42`) + window →
daily weather → per-dekad sums (`meteo_dekads()`, `:46`).

**Outputs:** `external_data/training/features.parquet` (table) and `cube.npz` (tensor (N, 27, 23) = 20
channels + GDD, rain, hot days, plus the observed mask) for the deep models.

Location (lon/lat) is **not** a feature by default: it would let the model memorise regions instead of
learning crops (`--use-location` turns it on for comparison).

---

## 8. EDA — `scripts/training/eda.py`

> **Before this, you need to know:** median and inter-quartile range (IQR), box plots, **ANOVA F-score**
> (how much a feature's mean differs between classes relative to the spread inside classes).

Writes `training/eda/`: class counts per season and source, sample map, cloud availability per dekad,
**median ± IQR season curves per crop** (NDVI, NDRE, LSWI, VH dB, VH/VV, cumulative GDD), phenology box
plots, top-25 ANOVA features per season, duplicate/conflicting-label check, and `summary.md` with warnings
(classes under 30 samples).

**Smoke-test findings (499 test samples):** Pakistan rabi had nearly no cloud gaps; median 27/27 clear
dekads, 10th percentile 19. Classes under 30: lentil, mustard, potato, sugarcane (in that small set).

### 8.1 Full-data EDA findings (2026-12-13, 20,617 samples)
- Clear optical dekads per sample: median **25 of 27**, 10th percentile 19. Weather present for 100 %.
- 72 samples share an exact location with another; **0** conflicting labels.
- **Rabi curves make physical sense:** wheat greens Dec, peaks late Jan–Feb (NDVI ~0.77), harvested by Apr;
  mustard peaks earlier (Dec–Jan); berseem stays green Nov–Mar (repeated cuts); rabi maize peaks Mar–Apr
  (spring maize, NDRE ~0.6); sugarcane flat and green all season; non-crop flat ~0.15.
  Top ANOVA features: NDRE/LSWI/EVI/NBR at dekads 21–24 (≈ late Jan to mid Feb).
- **Kharif:** sugarcane green from May; rice/cotton/maize/millet/sorghum peak Aug–Sep and overlap a lot;
  fallow and non-crop flat. Kharif "potato" (130, all Pakistan) has season GDD ≈ 250 → mountain fields,
  a pure **region** signal.
- **Leakage warning:** `dem` is the **#1 kharif separator** → it identifies regions/sources (Pakistan plains,
  hills, Sri Lanka), not crops. To be removed or tested in §10.
- **Source imbalance:** kharif is ~85 % Pakistan (cotton, fallow, sorghum, sugarcane, potato are Pakistan-only).
  Indian kharif = AgriFieldNet rice 128 + validation rice 61 (+ Sri Lanka 127). A kharif model will mostly
  have learned Pakistan; `--cv source` will show how it transfers.
- Rabi: AgriFieldNet 5,422 + Pakistan 6,875 + CGIAR India wheat 582 + Sri Lanka 372 + validation rice 18 + CropHarvest non-crop 25.
- **Classes under 30:** kharif lentil 11, kharif mustard 2, rabi millet 3, rabi sesame 8, rabi sorghum 17,
  rabi pea 23. ⏳ merge/drop decision pending.

---

## 9. Handling class imbalance (decided)
- Train only on classes with ≥ 30 samples (`--min-class`); merge small related classes
  (e.g. `--merge "lentil,gram,pea=pulses"`) — final merges decided after full EDA.
- `auto_class_weights="SqrtBalanced"`: the loss weight of class *c* ∝ √(N_max / N_c), so rare crops count
  more without over-amplifying noise.
- Report **macro-F1 / balanced accuracy / per-class recall**, not only accuracy.
- Pakistan capped at 800 per class (step 2). The owner chose to **wait for the full data** before any
  training, to avoid a biased first model.

---

## 9.1 Class plan and leaky features (decided 2026-12-13 with the owner)
Written once in `common.py` (`CLASS_PLAN`, `LEAKY_FEATURES`, `apply_class_plan()`) so every script and notebook uses the same:
- **rabi:** millet 3 + sesame 8 + sorghum 17 + pea 23 → one pooled **`other`** class (51 samples). 14 classes.
- **kharif:** lentil 11 and mustard 2 **dropped** (rabi crops labelled kharif → most likely label errors). 11 classes.
- **`dem`, `n_s2_obs` removed** from every model (region / data-quality proxies, §8.1).
- CGIAR India 179 failed points: **dropped** (not re-extracted S2-only).

## 9.2 Changes made before the full training (2026-12-13)
- **Peak-aligned features** `pk_*` (`features.peak_aligned()`): 7 channels (NDVI, NDRE, LSWI, EVI, NBR, VH_dB, VHVV_dB) at
  −9, −6, −3, 0, +3, +6, +9 dekads from each field's own NDVI peak + 3 slope features (52 columns). Reason: sowing dates
  differ by region (Punjab vs Bihar ~3 dekads); aligned on the peak, the same crop gives the same shape. Features now
  **780 columns, 778 used**.
- **One fold definition for all models** (`common.cv_splits()`): CatBoost, TempCNN, Transformer and the Presto baseline are
  scored on exactly the same samples → fair comparison + an ensemble of out-of-fold probabilities (`compare.py`).
- `train_temporal.py` now does the same 5-fold spatial CV (was a single 70/15/15 split) and a final model on all data.
- Feature sets in `train_catboost.py`: `engineered | presto | hybrid`, `--features-file`, `--drop-prefix` (rain leak test).
- **Seen-class metric** for source CV: a held-out dataset may contain crops no other dataset has (Pakistan-only kharif
  crops); `macro_f1_seen` scores only samples whose class was present in the training fold.
- `--gpu` flags (CatBoost `task_type=GPU`, PyTorch CUDA) and a `WC_DATA` environment variable for the data folder, so the
  identical code runs on Colab (CPU-only laptop: the full suite was ~1.5–2 h locally).

## 10. Feature selection strategy (code ready: `scripts/training/select_features.py`)

> **Before this, you need to know:** feature importance (how much each feature reduces the loss in the
> trees), **SHAP values**, correlation, **leakage** (a feature that reveals the answer for the wrong reason).

Planned, in this order:
1. **Leakage check first:** drop features that identify the *source* rather than the crop. Candidates:
   `met_rain_*` (source-dependent weather provider, §4), `n_s2_obs` (cloudiness differs by region),
   `dem` (region proxy). Test: train a model to predict `source` from features; features that predict
   source very well but not crop are suspects.
2. **Group ablation:** train with feature groups removed one at a time (per-dekad bands, indices, radar,
   phenology, weather) and compare spatial-CV macro-F1. Keeps groups that help in **unseen regions**.
3. **Redundancy pruning:** many per-dekad columns are highly correlated (neighbouring dekads). Drop one of
   each pair with |r| > 0.98 inside a channel.
4. **Importance-based cut:** keep the top-K by CatBoost importance / mean |SHAP| (K chosen where CV
   score stops improving).
5. Re-check that the kept features make physical sense (red-edge at peak season, harvest-time NDVI,
   rice VH dip).

### 10.1 Results, Colab run 1 (2026-12-13)

**Group ablation** (`ablation.csv`, quick CatBoost: lr 0.1, 3 block folds, so absolute values are a bit
higher than the full runs). Delta = macro-F1 change when the group is removed; negative = the group helps.

| Group removed | # cols | rabi Δ | kharif Δ |
|---|---|---|---|
| (all, 778 features) | — | 0.537 | 0.583 |
| per-dekad values | 540 | −0.026 | −0.016 |
| season statistics | 167 | −0.011 | −0.003 |
| phenology `ph_*` | 13 | −0.008 | −0.002 |
| peak-aligned `pk_*` | 52 | −0.004 | **+0.006** |
| radar summary `sar_*` | 6 | −0.001 | +0.002 |
| weather `met_*` | 7 | −0.010 | **−0.061** |

**Top-K** (importance after removing one of each pair with |r| > 0.98; 631–683 features survive pruning):

| K | 50 | 100 | 200 | 300 | 400 |
|---|---|---|---|---|---|
| rabi | 0.513 | 0.534 | 0.533 | **0.535** | 0.534 |
| kharif | 0.568 | 0.581 | 0.582 | **0.584** | 0.583 |

Rule "smallest K within 0.005 of the best" → **K = 100** for both seasons
(`selection/<season>/selected_features.json`). In the full runs the 100-feature model **did not beat** all
features (rabi 0.508 vs 0.514; kharif 0.490 vs 0.459 engineered, but below hybrid 0.520), so selection buys
speed, not accuracy.

**What it means**
- The per-dekad shape carries most of the signal, which is also why the time-series networks win (§13).
- Weather matters a lot in kharif (−0.061). Part of this is genuine (heat sums drive crop development),
  part is a **location shortcut**: within the Pakistan kharif set, crops are regional, and coarse 0.1°
  weather identifies the region. `met_rain_*` removed ("norain") cost only 0.002–0.005, so rain alone is
  not the shortcut.
- Peak-aligned features help rabi slightly and are neutral in kharif.

---

## 11. CatBoost training — `scripts/training/train_catboost.py`

> **Before this, you need to know:**
> - **Gradient boosting**: trees added one by one, each fixing the previous errors. CatBoost uses
>   symmetric (oblivious) trees and ordered boosting.
> - **Cross-validation**, **early stopping**, **out-of-fold (OOF)** predictions.
> - **Spatial autocorrelation**: nearby fields look alike.

**Run:** `python scripts/training/train_catboost.py --season rabi` (and `--season kharif`).

1. `load()` (`:46`): one season, optional merges and source exclusion, drop classes < `--min-class`.
2. `feature_columns()` (`:61`): all numeric non-meta columns (no lon/lat unless asked).
3. **Spatial CV** (`splits()`, `:68`): `StratifiedGroupKFold` with groups = **1° block** (default `--cv block`)
   or = **source dataset/country** (`--cv source`, the hardest test, closest to deploying in a new region).
   Random CV is available only for comparison: it **overestimates** accuracy because neighbours land in
   both train and test.
4. **Early stopping without leakage:** inside each training fold, 15 % of the **groups** are held out
   (`group_holdout()`, `common.py:161`, falls back to 0.1° sub-blocks, then random, when there are too few
   groups); the test fold is never used to pick the number of trees.
5. Model (`make_model()`, `:77`): MultiClass, lr 0.05, depth 6, L2 5, `border_count=64`,
   `SqrtBalanced` class weights, early stopping after 150 rounds without improvement.
   - `border_count` = histogram bins per feature. CatBoost's default 254 was **~8× slower** on 728 features
     (61 s vs 7.9 s per 100 iterations on the test set) for little gain → 64.
6. OOF probabilities → accuracy, balanced accuracy, macro-F1, per-class report, per-source accuracy,
   row-normalised confusion matrix.
7. **Unknown-crop threshold** (`unknown_threshold()`, `:85`): smallest top-probability cut-off at which the
   kept predictions reach the target precision (default 90 %). Below it the app should answer
   "uncertain / unknown". Reported with its **coverage** (share of fields still answered).
8. **Final model** on all data with `median(best iterations) × 1.1` trees → `model.cbm`, `meta.json`
   (classes, features, threshold, metrics, settings), `importance.csv/png`, `oof_predictions.parquet`.

**Smoke test (494 rabi test samples, random CV, NOT a real result):** accuracy 0.88, macro-F1 0.58–0.62;
wheat and gram good, mustard/fallow/sugarcane weak (12–34 samples). Pakistan 98.6 % vs AgriFieldNet 48 %:
AFN fields are tiny (~0.23 ha), so a 10 m pixel average mixes neighbours — expected to be the main
difficulty. Unknown threshold 0.41 → 94 % coverage at ≥ 90 % precision.

**Full results, Colab run 1 (T4 GPU, block CV, 5 folds, macro-F1):**

| Feature set | # features | rabi | kharif |
|---|---|---|---|
| engineered (all) | 778 | **0.514** | 0.459 |
| engineered, no `met_rain_*` | 776 | 0.509 | 0.457 |
| engineered, top-100 | 100 | 0.508 | 0.490 |
| Presto embeddings only | 128 | 0.420 | 0.456 |
| hybrid (engineered + Presto) | 906 | 0.505 | **0.520** |
| hybrid, top-K | 228 | 0.499 | 0.477 |

- Picked: rabi = **engineered, no rain** (0.509, within 0.005 of 0.514 with fewer features and no
  provider-dependent rain); kharif = **hybrid** (Presto adds +0.06 in kharif, nothing in rabi).
- Final models: `catboost_rabi_engineered_block_final` (1,935 trees; `meta.json` records
  `dropped_prefix = met_rain`) and `catboost_kharif_hybrid_block_final`.
- CV time on the T4: 44–214 s per run.

---

## 12. Deep temporal models — `scripts/training/train_temporal.py`

> **Before this, you need to know:** 1-D convolution over time, batch norm, dropout; self-attention and
> positional encoding (Transformer encoder); data augmentation; class-weighted cross-entropy.

- Input: `cube.npz` (N, 27, 23) + 1 "observed" flag channel (1 = real optical value, 0 = interpolated
  through clouds) so the network can trust filled values less.
- **Robust normalisation** per channel from training data only: `(x − median)/IQR`, clipped to ±10.
- **Spatial split** by block: 70 % train / 15 % validation (early stopping on macro-F1) / 15 % test.
- **Augmentation:** random ±1 dekad shift (sowing dates vary), Gaussian noise σ = 0.03, random 10 % dekad
  masking (extra clouds).
- **TempCNN** (`:46`, Pelletier et al. 2019): 3 × [Conv1d k=5 → BN → ReLU → dropout] → dense 256 → classes.
- **Temporal Transformer** (`:61`): linear embedding → learned positional encoding → 3 encoder layers
  (d=64, 4 heads) → attention pooling over time → classes (close in spirit to L-TAE / Presto).
- Loss: cross-entropy with √-balanced class weights, label smoothing 0.05; AdamW + OneCycle LR.
- Saves `model.pt` with weights, normalisation stats, classes, channels.

**Full results, Colab run 1 (block CV, same folds as CatBoost):**

| Model | rabi macro-F1 / acc | kharif macro-F1 / acc | CV time |
|---|---|---|---|
| **TempCNN** | **0.572** / 0.719 | **0.587** / 0.617 | 30–57 s |
| Temporal Transformer | 0.507 / 0.650 | 0.537 / 0.572 | — |

- TempCNN beats every CatBoost variant in both seasons (+0.06 rabi, +0.07 kharif over the best CatBoost).
  The Transformer is weaker: with ~7–13k samples, the convolution's built-in "nearby dekads matter"
  assumption is a better fit than attention learned from scratch.
- Final models (`--tag final`): rabi 45 epochs, kharif 19 epochs (= median best epoch × 1.1 + 1).
  Re-running the same CV for the final step gave rabi 0.565 instead of 0.572: GPU training is not bit-exact,
  so **differences under ~0.01 are noise**.

---

## 13. Evaluation and model comparison (Colab run 1, 2026-12-13)

Raw files: `external_data/results/colab_run1/` (`models/comparison.md`, every `metrics.json`, OOF
parquets, confusion PNGs, logs). Per-country numbers: `country_breakdown.txt` (computed locally from the
OOF probabilities).

### 13.1 Headline table (block CV = unseen 1° cells; macro-F1 is the main metric)

| Model | Season | macro-F1 (block CV) | macro-F1 (source CV) | accuracy (block) | unknown thr / coverage | notes |
|---|---|---|---|---|---|---|
| Old production model (Presto + CatBoost head, 1,484 synthetic labels, reported acc 0.927) | its 5 classes, both seasons | — | — | **0.508** (macro-F1 **0.323**; rabi 0.597, kharif 0.299) | — | measured zero-shot on 9,084 real labels in run 1 (`old_model_eval.txt`; the old model and this step were removed from the repo afterwards); cotton recall 0.004, rice 0.010, sugarcane over-predicted |
| CatBoost, engineered, no rain | rabi | 0.509 | 0.180 | 0.682 | 0.67 / 49 % | 776 features |
| CatBoost, hybrid (eng. + Presto) | kharif | 0.520 | 0.038 | 0.585 | 0.77 / 18 % | 906 features |
| **TempCNN** | rabi | **0.572** | 0.173 | 0.719 | 0.67 / 54 % | **chosen** |
| **TempCNN** | kharif | **0.587** | 0.039 | 0.617 | 0.86 / 39 % | **chosen** |
| Transformer | rabi / kharif | 0.507 / 0.537 | — | 0.650 / 0.572 | 0.87 / 21 %; 0.93 / 14 % | |
| Presto embeddings + CatBoost | rabi / kharif | 0.420 / 0.456 | — | 0.575 / 0.534 | | Presto alone is the weakest |
| Ensemble CatBoost + TempCNN (w = 0.5) | rabi | 0.569 | 0.187 | 0.735 | 0.56 / 53 % | best weight on OOF = 0 (TempCNN alone) |
| Ensemble CatBoost + TempCNN (w = 0.5) | kharif | 0.602 | 0.038 | 0.630 | 0.74 / 22 % | best weight 0.9 → 0.611, but tuned on the same OOF, so optimistic |

**Choice:** TempCNN for both seasons. The kharif ensemble is +0.015, near the ~0.01 noise level, and it
would need Presto running at prediction time; kept as an option, not the default.

### 13.2 Per class (TempCNN, block CV, F1)

- rabi: gram 0.85, berseem 0.84, wheat 0.81, maize 0.79, sugarcane 0.78, vegetable 0.70, mustard 0.69,
  fallow 0.60, potato 0.58, non-crop 0.58, cotton 0.50, rice 0.20, lentil 0.07, other 0.03.
- kharif: sugarcane 0.87, fallow 0.77, sesame 0.69, maize 0.63, non-crop 0.62, cotton 0.60,
  vegetable 0.57, millet 0.50, rice 0.42 (CatBoost hybrid: rice 0.76), potato 0.41, sorghum 0.38.
- Failing classes: rabi **lentil** (146 samples, confused with gram/mustard), **other** (51, a mixed bag by
  construction), rabi **rice** (180, mostly Sri Lanka, below).

### 13.3 Per country: the most important finding

| Season | Country | n | TempCNN acc | macro-F1 (classes present) |
|---|---|---|---|---|
| rabi | India | 6,029 | 0.661 | 0.330 |
| rabi | Pakistan | 6,875 | 0.806 | 0.613 |
| rabi | Sri Lanka | 372 | 0.089 | 0.067 |
| kharif | India | **128 (all rice)** | 0.688 (CatBoost hybrid 0.898) | — |
| kharif | Pakistan | 6,701 | 0.633 | 0.584 |
| kharif | Sri Lanka | 418 | 0.292 | 0.095 |

- **Kharif has almost no Indian data:** 128 rice fields. The kharif model is in practice a **Pakistan
  Punjab kharif model**. It should transfer best to agro-climatically similar NW India (Punjab, Haryana,
  W. UP, N. Rajasthan) and is unvalidated elsewhere in India.
- India rabi: wheat 0.80, mustard 0.60, fallow 0.67, gram 0.68 are usable; small Indian classes (maize 0.22,
  sugarcane 0.39, potato 0.04, berseem 0, lentil 0.09) are not yet. AgriFieldNet fields are tiny (median
  0.23 ha), so 10 m pixels mix in neighbours.
- **Sri Lanka fails in both seasons.** Its maha/yala seasons and wet-zone paddy do not fit the Indian
  rabi/kharif windows. Candidate for removal in a second run.

### 13.4 Source CV (leave one dataset out): why it is near zero

- kharif: the Pakistan ADB set is **6,701 of 7,310** samples. Holding it out leaves 609 training samples
  (mostly Sri Lanka + 128 Indian rice), and most Pakistan classes are then unseen. macro-F1 0.04 (0.06–0.07
  on seen classes only) measures **missing data**, not a model bug.
- rabi: 0.17–0.19 (99 % of test samples have their class seen in training). Training on India-only and
  predicting Pakistan (and the reverse) mostly gets wheat, mustard and rice right; everything else collapses.
  The model has learned region-specific crop signatures, so **a new region needs some local labels**.
- Unknown-threshold coverage at 90 % precision is 0–1 % in source CV: in a truly new region the model would
  (correctly) answer "uncertain" almost everywhere.

### 13.5 Error analysis after run 1 → plan v2 (2026-12-13)

Computed locally from the run-1 OOF probabilities and the label geometries:

| Finding | Evidence | Action in v2 |
|---|---|---|
| Small AgriFieldNet fields are mixed pixels | TempCNN accuracy on AFN by field-size fifth: 0.56 (< 0.12 ha) → 0.62 → 0.65 → 0.66 → 0.73 (> 0.46 ha). Top rabi errors: fallow → non-crop 358, → wheat 258, → mustard 159 | drop AFN fields **< 0.1 ha** (~10 S2 pixels): 722 samples, 468 of them fallow (`clean_labels.py` → `label_cleaning.csv`) |
| Lentil and the pooled `other` cannot be learned | lentil F1 0.07, `other` 0.03 | rabi: lentil + gram → **pulses**; drop `other` |
| Sorghum and millet are confused | among the top kharif confusions | kharif: → **millets** |
| Sri Lanka does not fit | accuracy 9 % rabi / 29 % kharif | exclude `_lka_` sources |
| **Pakistan rice is missed by TempCNN** (recall 0.13; CatBoost + Presto 0.62–0.64) | not label noise: all 800 Pakistan rice points sit in **two 1° blocks** (67_24: 454, 67_27: 346) and their NDVI peaks are **~4 dekads apart**. Block CV trains on one block and tests on the other, so a model that memorises calendar timing fails. Pakistan sampling is clustered for other crops too (cotton: 2 main blocks, wheat: 718 of 800 in one block) | TempCNN **per-sample time-shift augmentation** ±1 → test ±3 and ±5 dekads (`--max-shift`) |

First hypothesis, rejected: "Pakistan rice labels or point positions are wrong". The curves of missed rice look
like rice (late green-up, peak late Sept); the difference is timing between the two blocks.

Not done on purpose: dropping samples because the model disagrees with them (it would remove hard but
correct samples and inflate the score).

**Plan v2 sample counts:** rabi **12,202** → 12,183 after the < 30 rule drops rice (19; Sri Lanka gone);
11 classes. India 5,327, Pakistan 6,857. Kharif **6,857**; 10 classes; India 93 (rice), Pakistan 6,701.

**Code:** `common.PLANS` (`v1` = run 1, `v2` = run 2), chosen with env `WC_PLAN` (default `v1`, the shipped plan; see §14.1) and written
into every `metrics.json` / `meta.json` / `model.pt` as `plan`. `clean_labels.py` (new). `train_temporal.py
--max-shift`. Notebook `notebooks/03_colab_run2.ipynb` (reuses `wc_colab.zip` + small `wc_run2.zip` =
new scripts + run-1 Presto embeddings). Smoke-tested locally (clean → CatBoost hybrid → TempCNN s3
block + source + final → compare/ensemble → CatBoost final).

**Fairness note for the comparison:** v2 removes samples (small fields, Sri Lanka), so run-2 scores are on
an easier test set. Run 1 will be re-scored on the same v2 samples and classes before claiming any gain.

---

## 14. Run 1 declared final, and integration (2026-12-13)

### 14.1 Decision
The owner declared **run 1 final**. The shipped models are the run-1 TempCNNs trained on all block-CV data
(`*_block_final/model.pt`), copied to `models/crop/tempcnn_rabi.pt` and `models/crop/tempcnn_kharif.pt`
(~2 MB each, DVC-tracked like the other checkpoints). Run 2 (plan v2) stays prepared but not run:
`common.PLANS` holds `v1` and `v2`, and the default `WC_PLAN` was set back to **v1**, the plan the shipped
models were trained with, so serving and training agree.

| Model | Epochs (final fit) | Unknown threshold (90 % precision) | Coverage at threshold |
|---|---|---|---|
| TempCNN rabi (14 classes) | 45 | 0.65 | 52 % of fields |
| TempCNN kharif (11 classes) | 19 | 0.86 | 38 % of fields |

At serving time gram + lentil are reported as **pulses** and sorghum + millet as **millets**
(probabilities summed), because the run-1 analysis showed these pairs are not separable from orbit.

### 14.2 What the integration added
- `services/worldcereal_service/crop_model.py`: for one field polygon and season it
  1. fetches dekad S2 medians (SCL cloud mask) and S1 VV/VH means over the polygon from CDSE openEO
     (`aggregate_spatial`, cached), and daily weather from Open-Meteo at the 0.1° cell centre;
  2. builds the model input with the **same functions as training** (`clean_long → add_indices → to_cube
     → fill_gaps`, imported from `scripts/training/common.py`) → a (27 dekads × 24 channels) cube;
  3. normalises with the stored median/IQR, runs the TempCNN, applies the unknown threshold, groups
     pulses/millets, and returns class, confidence, `flagged_uncertain`, top-3, the NDVI curve, warnings
     (e.g. kharif outside Pakistan-like conditions) and model provenance.
- `app.py` (v0.3.0): `POST /classify-crop`; `/classify-field` routes to it when
  `WORLDCEREAL_FIELD_MODEL=tempcnn` (default); old path kept at `/classify-field/legacy`; `/health` lists
  the loaded crop models. Season `auto` = the latest finished season.
- Backend `routers/classification.py`: forwards to the service when `WORLDCEREAL_SERVICE_URL` is set,
  otherwise falls back to the legacy CatBoost. Frontend sends the drawn field geometry and `season: "auto"`
  and knows the new class names.
- Docker: the service image sets `WC_CROP_MODEL_DIR=/models/crop`; compose mounts `scripts/training`
  read-only as `/training_code`.

### 14.3 Verification
- **Train–serve parity**: on 300 training samples, the service's `build_input` reproduced the training
  cube exactly (max abs diff 0.0) and the prediction matched 300/300.
- `tests/services/test_crop_model.py`: 7 tests pass (season windows, dekad weather, input building,
  grouping, auto season). With the existing pipeline and ML tests: 16 pass.
- End-to-end with mocked satellite fetch: an AgriFieldNet rice field → rice 0.96; a Pakistan wheat field →
  wheat 0.87.

### 14.4 What-if re-scoring of the shipped model (why the headline numbers look low)
The run-1 TempCNN out-of-fold predictions re-scored after removing known problems, one step at a time
(macro-F1 / accuracy, block CV). No retraining: this only shows how much each problem costs.

| Step | Rabi | Kharif |
|---|---|---|
| As reported | 0.572 / 0.719 | 0.587 / 0.617 |
| − Sri Lanka points | 0.571 / 0.737 | 0.597 / 0.637 |
| − AgriFieldNet fields < 0.1 ha | 0.576 / 0.747 | 0.597 / 0.637 |
| + look-alike groups (pulses, millets), drop `other` / rabi rice | **0.716 / 0.752** | **0.626 / 0.659** |

Ensemble: rabi 0.586 → 0.730, kharif 0.613 → 0.638. Confident predictions (top probability ≥ 0.8):
rabi 38 % of fields at 93.7 % correct, kharif 48 % at 85.8 % correct. Reading: Sri Lanka costs accuracy but
little macro-F1; the largest single effect is look-alike crops (gram vs lentil, sorghum vs millet).
Details: `external_data/results/colab_run1/whatif_analysis.txt`, `country_breakdown.txt`.

---

## 15. The experiment notebook — `notebooks/01_crop_training_catboost.ipynb`
Runs the same steps interactively with plots and plain-language notes: load → clean → gap-filling demo on
the cloudiest sample → features → phenology demo → EDA → spatial split → CatBoost CV → metrics →
unknown threshold curve → importance → save. It imports the **same functions** as the scripts
(`common.py`, `features.py`), so notebook and production results match. Kernel:
"Python (worldcereal .venv)". Executed end to end on the 499-sample test set.

---

## 16. Decision log
| Date | Decision | Why |
|---|---|---|
| 2026-12-12 | Public data only, no survey | owner's constraint |
| 2026-12-12 | AgriFieldNet = rabi 2021-22 | season test: March NDVI wheat 0.71 vs fallow 0.35 |
| 2026-12-12 | Pakistan cap 800 per (source, season, label) | keep India from being swamped |
| 2026-12-12 | 1° clusters + ≤400 per job, skip < 5 | per-job credit floor; request-size limit |
| 2026-12-12 | Weather from Open-Meteo, gaps from NASA POWER | AGERA5 not on CDSE; Open-Meteo quota; no login |
| 2026-12-12 | `border_count=64` | 8× faster, little accuracy cost |
| 2026-12-12 | Wait for full data before training | avoid an imbalanced, biased first model |
| 2026-12-13 | 1 m polygon inset | fix TopologyException on adjacent fields |
| 2026-12-13 | Drop 10° sparse grouping | 202 credits and failed |
| 2026-12-13 | Skip all 903 sparse samples | cost/instability; non-crop already plentiful |
| 2026-12-13 | Give up on job `70_31…_c00` after 2 failures | 0 input pixels, unclear backend error; 230 Pakistan rabi points |
| 2026-12-13 | Rabi `other` class; drop kharif lentil/mustard; drop `dem`, `n_s2_obs`; drop CGIAR 179 | EDA (§8.1, §9.1) |
| 2026-12-13 | Add peak-aligned features | sowing-date shifts between regions |
| 2026-12-13 | Run the training suite on Colab GPU | ~1.5–2 h on the CPU-only laptop |
| 2026-12-13 | Patch vendored Presto: encoding tables always created on CPU | `.cuda()` inside `single_file_presto.py` crashed on a GPU machine (device mismatch) |
| 2026-12-13 | Colab run 1: TempCNN chosen for rabi and kharif | best block-CV macro-F1 in both seasons (0.572 / 0.587); ensemble gain ≤ noise |
| 2026-12-13 | Feature selection K = 100 kept as an option, not used | no accuracy gain over all features |
| 2026-12-13 | Plan v2 for run 2: drop AFN < 0.1 ha, pulses / millets groups, drop `other` and Sri Lanka, TempCNN shift ±3/±5 | run-1 error analysis (§13.5); owner approved |
| 2026-12-13 | Run 1 declared final; run 2 not run; default plan back to v1 | owner's decision (interview deadline); shipped models must match the plan they were trained on |
| 2026-12-13 | Serve pulses / millets as groups | pairs not separable (what-if §14.4) |

## 17. Numbers cheat-sheet
- Harmonised samples: **22,036**; in main extraction: **21,133** in **146** jobs; sparse: **903** (skipped).
- AgriFieldNet: **5,551** fields, median **0.23 ha**.
- Time axis: **27 dekads** per season window; **20** per-dekad channels; **~727** tabular features.
- Credits: 13 per 131-sample test job; 9 per 368-sample job; failed 10° sparse job 202.
- Weather: 2,436 cell-windows = 1,434 Open-Meteo + 1,002 NASA POWER (593 requests).
- Training set after class plan: rabi **13,294** (India 6,029 · Pakistan 6,875 · Sri Lanka 372 · other 18),
  kharif **7,310** (India 128 · Pakistan 6,701 · Sri Lanka 418 · other 63). Features: **778** used.
- Run 1 best (block CV, TempCNN): rabi macro-F1 **0.572**, acc **0.719**; kharif macro-F1 **0.587**,
  acc **0.617**. Best CatBoost: 0.514 / 0.520. Old model on real labels: acc 0.508, macro-F1 0.323.
- What-if (grouped look-alikes, no Sri Lanka / tiny fields): rabi **0.716**, kharif **0.626** macro-F1.
- Serving: thresholds rabi 0.65 (coverage 52 %), kharif 0.86 (38 %); parity 300/300.
