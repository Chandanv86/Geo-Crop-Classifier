"""
Fetches Sentinel-1/2 + ERA5 + DEM time-series for a field polygon's bounding
box via openEO (PLAN.md Part 6.2). This is the SAME Sentinel-2 access path
as imagery_service/sentinel2_fallback_client.py — factor these into a shared
lib if you productionize (kept separate here for scaffold clarity).
"""
from __future__ import annotations

import os
from typing import Tuple

try:
    import openeo
except ImportError:
    openeo = None

CDSE_BACKEND = os.getenv("OPENEO_BACKEND_URL", "https://openeo.dataspace.copernicus.eu")

S2_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
S1_BANDS = ["VV", "VH"]


def get_connection():
    if openeo is None:
        raise RuntimeError("`pip install openeo` first.")
    connection = openeo.connect(CDSE_BACKEND)
    connection.authenticate_oidc_client_credentials(
        client_id=os.environ["CDSE_CLIENT_ID"],
        client_secret=os.environ["CDSE_CLIENT_SECRET"],
    )
    return connection


def fetch_field_timeseries(
    field_bbox: Tuple[float, float, float, float],
    year: int,
    buffer_deg: float = 0.001,
) -> str:
    """
    Submits an openEO batch job for S2 (monthly median composite) + S1
    (monthly median VV/VH) over one calendar year, for the field's bbox.

    Returns a local path to the downloaded multi-band GeoTIFF stack.

    GAP (README Gap #7): this is a SYNCHRONOUS call (`start_and_wait`) which
    is fine for local testing on one field but WRONG for production — real
    openEO jobs can take minutes, and PLAN.md Part 9.1 explicitly calls for
    this to run as an async orchestrator step (Celery/Temporal), not inline
    in a request handler. Also: ERA5 and DEM fetching are NOT implemented
    here yet (only S1+S2) — Presto's full 16-channel input needs those too.
    """
    if openeo is None:
        raise RuntimeError("`pip install openeo` first.")
    minx, miny, maxx, maxy = field_bbox
    spatial_extent = {
        "west": minx - buffer_deg,
        "south": miny - buffer_deg,
        "east": maxx + buffer_deg,
        "north": maxy + buffer_deg,
    }
    connection = get_connection()

    s2 = connection.load_collection(
        "SENTINEL2_L2A",
        spatial_extent=spatial_extent,
        temporal_extent=[f"{year}-01-01", f"{year}-12-31"],
        bands=S2_BANDS,
    ).aggregate_temporal_period(period="month", reducer="median")

    s1 = connection.load_collection(
        "SENTINEL1_GRD",
        spatial_extent=spatial_extent,
        temporal_extent=[f"{year}-01-01", f"{year}-12-31"],
        bands=S1_BANDS,
    ).aggregate_temporal_period(period="month", reducer="median")

    # TODO: merge_cubes(s2, s1) once band/temporal alignment is verified;
    # left as two separate downloads in this scaffold to keep the openEO
    # process graph simple and debuggable.
    out_dir = "/tmp/worldcereal_fetch"
    os.makedirs(out_dir, exist_ok=True)

    s2_job = s2.save_result(format="GTiff").create_job()
    s2_job.start_and_wait()
    s2_job.get_results().download_files(out_dir)

    s1_job = s1.save_result(format="GTiff").create_job()
    s1_job.start_and_wait()
    s1_job.get_results().download_files(out_dir)

    return out_dir
