"""
The end-to-end field-processing workflow, expressed as a chain of Celery
tasks. Each task calls the corresponding microservice over HTTP (kept as
simple synchronous HTTP calls for scaffold clarity — a real deployment
would likely use gRPC or an internal message format, but HTTP+JSON is a
perfectly reasonable starting point and easiest to debug).
"""
import httpx

from celery_app import celery_app

IMAGERY_SERVICE_URL = "http://imagery_service:8002"
SEGMENTATION_SERVICE_URL = "http://segmentation_service:8003"
WORLDCEREAL_SERVICE_URL = "http://worldcereal_service:8004"


@celery_app.task(bind=True, max_retries=3, default_retry_delay=30)
def fetch_imagery_task(self, lat: float, lon: float):
    try:
        resp = httpx.post(
            f"{IMAGERY_SERVICE_URL}/imagery/for-field-click",
            json={"lat": lat, "lon": lon},
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPError as exc:
        raise self.retry(exc=exc)


@celery_app.task(bind=True, max_retries=2, default_retry_delay=15)
def segment_field_task(self, geotiff_path: str, lat: float, lon: float):
    try:
        resp = httpx.post(
            f"{SEGMENTATION_SERVICE_URL}/segment",
            json={"geotiff_path": geotiff_path, "click_lat": lat, "click_lon": lon},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPError as exc:
        raise self.retry(exc=exc)


@celery_app.task(bind=True, max_retries=1)
def classify_field_task(self, field_bbox: list, year: int):
    """
    GAP: worldcereal_service/app.py's /classify-field route itself still
    raises NotImplementedError (README Gaps #8-9) — this task will surface
    that error until those are fixed. Left wired up so the orchestration
    shape is complete and only the leaf implementation needs finishing.
    """
    resp = httpx.post(
        f"{WORLDCEREAL_SERVICE_URL}/classify-field",
        json={"field_bbox": field_bbox, "year": year},
        timeout=600,  # openEO jobs can be slow — see data_fetch.py gap notes
    )
    resp.raise_for_status()
    return resp.json()


def run_full_pipeline(lat: float, lon: float, year: int):
    """
    Convenience chain-runner (NOT itself a Celery task) showing the intended
    sequence. In a real deployment, wire this via `celery.chain(...)` so
    each step's Celery-level retry semantics apply, and so the frontend can
    poll a single job id rather than three.
    """
    imagery = fetch_imagery_task.delay(lat, lon).get()
    segmentation = segment_field_task.delay(imagery["geotiff_path"], lat, lon).get()
    bbox = _polygon_to_bbox(segmentation["polygon"])
    classification = classify_field_task.delay(bbox, year).get()
    return {"imagery": imagery, "segmentation": segmentation, "classification": classification}


def _polygon_to_bbox(geojson: dict):
    from shapely.geometry import shape

    geom = shape(geojson["features"][0]["geometry"])
    return list(geom.bounds)
