"""
Season crop-type prediction for one field with the TempCNN trained on public field labels
(guide Part 10, journal §12-13). Serving follows the training path step by step, using the SAME
functions, so there is no train/serve skew:

  1. fetch_dekads()     openEO on CDSE, the same process graph as the training extraction
                        (scripts/datasets/extract_timeseries_openeo.py): Sentinel-2 L2A with the SCL cloud
                        mask, median per dekad; Sentinel-1 sigma0 mean per dekad on the S2 grid; then the
                        mean over the field polygon (aggregate_spatial). DEM is not needed by the TempCNN.
  2. fetch_weather()    Open-Meteo archive, daily Tmax / Tmin / rain at the 0.1-degree cell centre
                        (same rule as scripts/datasets/fetch_meteo_openmeteo.py).
  3. build_input()      common.clean_long -> add_indices -> to_cube -> fill_gaps (training code), plus
                        GDD / rain / hot days per dekad (same formulas as features.meteo_dekads) and the
                        "observed" flag channel  ->  one (27, 24) tensor.
  4. predict()          normalise with the training median / IQR stored in model.pt, TempCNN, softmax.
  5. classify()         look-alike classes are reported together (gram + lentil = pulses, sorghum + millet =
                        millets: they cannot be told apart reliably, journal §13.5), top-3 crops, and
                        "uncertain" when the top probability is below the threshold that gave 90 % precision
                        in spatial cross-validation.

Season windows (27 dekads): rabi Sep 1 (Y-1) .. Jun 1 (Y); kharif Apr 1 (Y) .. Jan 1 (Y+1).

Model files: models/crop/tempcnn_<season>.pt (env WC_CROP_MODEL_DIR). The training code folder is found at
<repo>/scripts/training (env WC_TRAINING_CODE), e.g. mounted into the container.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[2]
TRAINING_CODE = Path(os.getenv("WC_TRAINING_CODE", _ROOT / "scripts" / "training"))
if str(TRAINING_CODE) not in sys.path:
    sys.path.insert(0, str(TRAINING_CODE))
from common import (N_DEKADS, S1_BANDS, S2_BANDS, TS_CHANNELS, add_indices, clean_long,  # noqa: E402
                    dekad_number, fill_gaps, to_cube, window_start_for)

MODEL_DIR = Path(os.getenv("WC_CROP_MODEL_DIR", _ROOT / "models" / "crop"))
CACHE_DIR = Path(os.getenv("WORLDCEREAL_CACHE_DIR", _ROOT / ".cache" / "worldcereal"))
SCL_INVALID = [0, 1, 3, 8, 9, 10, 11]          # same as the training extraction
T_BASE = {"rabi": 5.0, "kharif": 10.0}         # same as features.T_BASE
HOT_DAY_C = 35.0                               # same as features.HOT_DAY_C
OUTPUT_GROUPS = {"rabi": {"gram": "pulses", "lentil": "pulses"},
                 "kharif": {"sorghum": "millets", "millet": "millets"}}
MIN_S2_DEKADS = 4                              # training dropped samples with fewer clear dekads
OPEN_METEO = "https://archive-api.open-meteo.com/v1/archive"

_models: dict = {}


# ------------------------------------------------------------------------------------------ season window
def season_window(season: str, year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = window_start_for(pd.Series([season]), pd.Series([year])).iloc[0]
    end = pd.Timestamp(f"{year}-06-01") if season == "rabi" else pd.Timestamp(f"{year + 1}-01-01")
    return start, end


# ------------------------------------------------------------------------------------------ 1. satellite
def fetch_dekads(geometry: dict, season: str, year: int, use_cache: bool = True) -> pd.DataFrame:
    """Field-mean dekad time series: columns date, B02..B12 (reflectance x 1e4), VV, VH (linear)."""
    start, end = season_window(season, year)
    key = json.dumps({"g": geometry, "s": season, "y": year, "v": 1}, sort_keys=True)
    path = CACHE_DIR / f"dekads_{season}_{year}_{hashlib.sha1(key.encode()).hexdigest()[:16]}.csv"
    if not (use_cache and path.exists() and path.stat().st_size > 0):
        import data_fetch                         # openEO connection + CDSE login
        con = data_fetch.get_connection()
        import shapely.geometry as sg
        minx, miny, maxx, maxy = sg.shape(geometry).bounds
        pad = 0.002
        extent = {"west": minx - pad, "south": miny - pad, "east": maxx + pad, "north": maxy + pad}
        temporal = [start.date().isoformat(), end.date().isoformat()]
        s2 = con.load_collection("SENTINEL2_L2A", spatial_extent=extent, temporal_extent=temporal,
                                 bands=S2_BANDS + ["SCL"], max_cloud_cover=95)
        scl = s2.band("SCL")
        invalid = None
        for c in SCL_INVALID:
            invalid = (scl == c) if invalid is None else (invalid | (scl == c))
        s2 = s2.filter_bands(S2_BANDS).mask(invalid).aggregate_temporal_period(period="dekad", reducer="median")
        s1 = (con.load_collection("SENTINEL1_GRD", spatial_extent=extent, temporal_extent=temporal, bands=S1_BANDS)
              .sar_backscatter(coefficient="sigma0-ellipsoid")
              .aggregate_temporal_period(period="dekad", reducer="mean")
              .resample_cube_spatial(s2))
        fc = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": geometry}]}
        vec = s2.merge_cubes(s1).aggregate_spatial(geometries=fc, reducer="mean")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        try:
            vec.download(str(tmp), format="CSV")
        except Exception as e:  # noqa: BLE001 - back-end errors vary; fall back to a batch job
            logger.warning("synchronous openEO request failed (%s); using a batch job", e)
            job = vec.create_job(out_format="CSV", title=f"crop-{season}-{year}")
            job.start_and_wait()
            job.get_results().get_assets()[0].download(str(tmp))
        os.replace(tmp, path)
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    return df[["date"] + S2_BANDS + S1_BANDS]


# ------------------------------------------------------------------------------------------ 2. weather
def fetch_weather(lon: float, lat: float, season: str, year: int) -> pd.DataFrame:
    """Daily tmax, tmin, precip_mm for the 0.1-degree cell that contains the field (training rule)."""
    import httpx
    start, end = season_window(season, year)
    clat, clon = (np.floor(lat / 0.1) + 0.5) * 0.1, (np.floor(lon / 0.1) + 0.5) * 0.1
    last = min(end - pd.Timedelta(days=1), pd.Timestamp.today().normalize() - pd.Timedelta(days=6))
    r = httpx.get(OPEN_METEO, timeout=60, params={
        "latitude": round(clat, 3), "longitude": round(clon, 3), "start_date": start.date().isoformat(),
        "end_date": last.date().isoformat(), "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "timezone": "UTC"})
    r.raise_for_status()
    d = r.json()["daily"]
    return pd.DataFrame({"date": pd.to_datetime(d["time"]), "tmax": d["temperature_2m_max"],
                         "tmin": d["temperature_2m_min"], "precip_mm": d["precipitation_sum"]})


def weather_dekads(daily: pd.DataFrame | None, season: str, year: int) -> np.ndarray:
    """(27, 3): GDD sum, rain sum, hot-day count per dekad; NaN where there is no weather."""
    out = np.full((N_DEKADS, 3), np.nan, dtype=np.float32)
    if daily is None or daily.empty:
        return out
    start, _ = season_window(season, year)
    m = daily.copy()
    m["t"] = (dekad_number(m.date) - dekad_number(pd.Series([start])).iloc[0]).astype(int)
    m = m[(m.t >= 0) & (m.t < N_DEKADS)]
    m["gdd"] = np.maximum(0.0, (m.tmax + m.tmin) / 2 - T_BASE[season])
    m["hot"] = (m.tmax > HOT_DAY_C).astype(float)
    agg = m.groupby("t")[["gdd", "precip_mm", "hot"]].sum()
    out[agg.index.to_numpy()] = agg.to_numpy(np.float32)
    return out


# ------------------------------------------------------------------------------------------ 3. tensor
def build_input(dekads: pd.DataFrame, season: str, year: int, weather: np.ndarray, median_fallback=None):
    """Training preprocessing for one field. Returns x (27, 24) incl. OBS flag, and diagnostics."""
    df = dekads.assign(sample_id="field", season=season, year=year, label="?", source="serving", DEM=np.nan)
    df = add_indices(clean_long(df))
    if df.empty:
        raise ValueError("no Sentinel observations inside the season window")
    cube, _ = to_cube(df)
    n_s2 = int((~np.isnan(cube[0, :, TS_CHANNELS.index("NDVI")])).sum())
    if n_s2 < MIN_S2_DEKADS:
        raise ValueError(f"only {n_s2} cloud-free Sentinel-2 dekads in the season (need >= {MIN_S2_DEKADS})")
    filled, obs = fill_gaps(cube)
    filled = filled[0]
    missing = [ch for j, ch in enumerate(TS_CHANNELS) if np.isnan(filled[:, j]).any()]
    if missing and median_fallback is not None:
        # training filled a sample's missing radar with the per-dekad median of all samples; one field
        # alone has no population, so the per-channel training median is used instead (flagged)
        for ch in missing:
            j = TS_CHANNELS.index(ch)
            filled[:, j] = np.where(np.isnan(filled[:, j]), median_fallback[j], filled[:, j])
    x = np.concatenate([filled, np.nan_to_num(weather, nan=0.0),
                        obs[0][:, [TS_CHANNELS.index("NDVI")]].astype(np.float32)], axis=1)
    diag = {"cloud_free_s2_dekads": n_s2, "radar_dekads": int((~np.isnan(cube[0, :, TS_CHANNELS.index("VH_dB")])).sum()),
            "filled_from_training_median": missing, "weather_available": bool(np.isfinite(weather).any()),
            "ndvi": filled[:, TS_CHANNELS.index("NDVI")]}
    return x.astype(np.float32), diag


# ------------------------------------------------------------------------------------------ 4. model
def load_model(season: str) -> dict:
    if season not in _models:
        import torch
        from temporal_nets import TempCNN, TemporalTransformer
        path = MODEL_DIR / f"tempcnn_{season}.pt"
        if not path.exists():
            raise FileNotFoundError(f"crop model not found: {path} (see guide Part 10.10)")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = (TempCNN if ck["arch"] == "tempcnn" else TemporalTransformer)(len(ck["channels"]), len(ck["classes"]), ck["T"])
        net.load_state_dict(ck["state_dict"])
        net.eval()
        _models[season] = {"net": net, "classes": list(ck["classes"]), "median": np.asarray(ck["median"], np.float32),
                           "iqr": np.asarray(ck["iqr"], np.float32), "channels": [str(c) for c in ck["channels"]],
                           "threshold": float(ck["metrics"]["unknown_threshold"]), "metrics": ck["metrics"],
                           "file": path.name}
    return _models[season]


def predict(x: np.ndarray, season: str) -> np.ndarray:
    """x (N, 27, 24) -> probabilities (N, n_classes), same normalisation as train_temporal.train_one."""
    import torch
    m = load_model(season)
    z = np.clip((x - m["median"]) / m["iqr"], -10, 10).astype(np.float32)
    with torch.no_grad():
        return torch.softmax(m["net"](torch.from_numpy(z)), 1).numpy()


def group_probabilities(p: np.ndarray, classes: list, season: str):
    mp = OUTPUT_GROUPS.get(season, {})
    names = list(dict.fromkeys(mp.get(c, c) for c in classes))
    out = np.zeros((p.shape[0], len(names)), dtype=p.dtype)
    for j, c in enumerate(classes):
        out[:, names.index(mp.get(c, c))] += p[:, j]
    return out, names


# ------------------------------------------------------------------------------------------ 5. answer
def classify(geometry: dict, season: str, year: int, dekads: pd.DataFrame | None = None,
             daily_weather: pd.DataFrame | None = None) -> dict:
    """Full chain for one field polygon (GeoJSON, EPSG:4326). `dekads` / `daily_weather` skip the downloads."""
    import shapely.geometry as sg
    m = load_model(season)
    warnings = []
    if dekads is None:
        dekads = fetch_dekads(geometry, season, year)
    if daily_weather is None:
        c = sg.shape(geometry).representative_point()
        try:
            daily_weather = fetch_weather(c.x, c.y, season, year)
        except Exception as e:  # noqa: BLE001
            warnings.append(f"weather unavailable ({type(e).__name__}); weather channels set to 0 as in training")
    x, diag = build_input(dekads, season, year, weather_dekads(daily_weather, season, year), m["median"])
    p_raw = predict(x[None], season)
    p, names = group_probabilities(p_raw, m["classes"], season)
    order = np.argsort(-p[0])
    top = float(p[0, order[0]])
    if diag["filled_from_training_median"]:
        warnings.append("missing channels filled with training medians: " + ", ".join(diag["filled_from_training_median"]))
    if not diag["weather_available"]:
        warnings.append("no weather data for this season window")
    if season == "kharif":
        warnings.append("kharif model is trained mostly on Pakistan Punjab/Sindh labels; least reliable outside NW India")
    ndvi = diag["ndvi"]
    start, _ = season_window(season, year)
    return {
        "class": names[order[0]],
        "confidence": round(top, 3),
        "flagged_uncertain": bool(top < m["threshold"]),
        "top3": [{"crop": names[i], "probability": round(float(p[0, i]), 3)} for i in order[:3]],
        "probabilities": {names[i]: round(float(p[0, i]), 3) for i in order},
        "season": season, "year": year,
        "window_start": start.date().isoformat(),
        "ndvi_dekads": [round(float(v), 3) for v in ndvi],
        "features": {"Cloud-free S2 dekads": diag["cloud_free_s2_dekads"], "Radar dekads": diag["radar_dekads"],
                     "Peak NDVI": round(float(ndvi.max()), 3), "Peak NDVI dekad": int(ndvi.argmax())},
        "warnings": warnings,
        "provenance": (f"TempCNN {season} model ({m['file']}), trained on public field labels; "
                       f"spatial-CV macro-F1 {float(m['metrics']['macro_f1']):.2f}"),
        "model_info": {"model": m["file"], "label_source": "public field labels (WorldCereal RDM, AgriFieldNet, "
                       "CropHarvest)", "unknown_threshold": m["threshold"],
                       "cv_macro_f1": round(float(m["metrics"]["macro_f1"]), 3), "cv": "spatial block CV, 5 folds"},
    }


def seasons_to_run(year: int, season: str = "auto", today: pd.Timestamp | None = None) -> list[str]:
    """'rabi' / 'kharif' as asked; 'both'; or 'auto' = the latest season of `year` whose window has ended
    (kharif needs Jan 1 of year+1, rabi Jun 1 of year)."""
    if season in ("rabi", "kharif"):
        return [season]
    today = today or pd.Timestamp.today().normalize()
    done = [s for s in ("rabi", "kharif") if season_window(s, year)[1] <= today]
    if season == "both":
        return done or ["rabi"]
    return done[-1:] or ["rabi"]
