"""
Sentinel-2 fallback imagery client.

This is the ONE imagery source in this project with zero licensing risk and
a genuinely stable, documented API (Copernicus Data Space Ecosystem / openEO).
Resolution is only 10m, so it is NOT suitable as the primary source for SAM2
field-boundary detection on small Indian fields — its real role is:
  (a) a legally-clean fallback / prototyping source, and
  (b) the actual data source for the downstream WorldCereal Presto+CatBoost
      inference stage regardless of which imagery was used for boundary
      detection (see worldcereal_service/data_fetch.py).

Requires a free Copernicus Data Space Ecosystem account (CDSE_CLIENT_ID /
CDSE_CLIENT_SECRET in .env).
"""
from __future__ import annotations

import os
from typing import Tuple

try:
    import openeo
except ImportError:  # pragma: no cover
    openeo = None  # library is optional at import time so this file can be
    # imported for type-checking / tests without the heavy openeo package


CDSE_BACKEND = os.getenv("OPENEO_BACKEND_URL", "https://openeo.dataspace.copernicus.eu")


def get_connection():
    if openeo is None:
        raise RuntimeError("`pip install openeo` first.")
    connection = openeo.connect(CDSE_BACKEND)
    connection.authenticate_oidc_client_credentials(
        client_id=os.environ["CDSE_CLIENT_ID"],
        client_secret=os.environ["CDSE_CLIENT_SECRET"],
    )
    return connection


def fetch_true_color_tile(
    bbox: Tuple[float, float, float, float], date: str
) -> bytes:
    """
    Fetch a single-date true-color Sentinel-2 composite for a small AOI, for
    use as a low-res fallback in the segmentation service.

    GAP: this issues a synchronous openEO batch job and blocks until done,
    which can take minutes. In production this MUST go through the job
    orchestrator (services/orchestrator) as an async step, not be called
    directly from a request handler.
    """
    connection = get_connection()
    minx, miny, maxx, maxy = bbox
    cube = connection.load_collection(
        "SENTINEL2_L2A",
        spatial_extent={"west": minx, "south": miny, "east": maxx, "north": maxy},
        temporal_extent=[date, date],
        bands=["B04", "B03", "B02"],
    )
    result = cube.save_result(format="GTiff")
    job = result.create_job()
    job.start_and_wait()
    results = job.get_results()
    results.download_files("/tmp/s2_fallback")
    with open("/tmp/s2_fallback/openEO.tif", "rb") as f:
        return f.read()
