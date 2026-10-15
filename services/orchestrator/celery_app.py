"""
Celery app definition — the "Phase 0-1" job orchestrator (PLAN.md Part 9.1).

GAP (README Gap #11): PLAN.md recommends evaluating Temporal.io once this
pipeline needs robust multi-step retry/resume (imagery fetch -> SAM2 ->
WorldCereal each can independently fail). This Celery setup is the
"good enough to start" version — it does NOT implement step-level resume
(if step 3 of 4 fails, the whole chain must be retried from step 1).
"""
import os

from celery import Celery

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery("worldcereal_orchestrator", broker=REDIS_URL, backend=REDIS_URL)
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Asia/Kolkata",
    enable_utc=True,
    task_track_started=True,
)
