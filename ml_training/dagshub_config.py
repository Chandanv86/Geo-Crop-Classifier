import os
import sys

# Ensure UTF-8 output on Windows consoles to prevent emoji encoding errors (e.g. MLflow runner emoji)
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
os.environ["PYTHONIOENCODING"] = "utf-8"


def _load_env():
    """Load .env from project root BEFORE importing dagshub/mlflow."""
    env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    key = key.strip()
                    value = value.strip()
                    if key and key not in os.environ:
                        os.environ[key] = value


_load_env()

_token = os.environ.get("DAGSHUB_TOKEN", "")
if _token:
    os.environ["DAGSHUB_USER_TOKEN"] = _token

import mlflow


def init_tracking(experiment_name: str):
    """Initialize direct DagsHub + MLflow tracking for an experiment."""
    repo_owner = os.environ.get("DAGSHUB_REPO_OWNER", "Chandanv86")
    repo_name = os.environ.get("DAGSHUB_REPO_NAME", "SAM2_WorldCereal_Prediction_Pipeline")
    token = os.environ.get("DAGSHUB_TOKEN", "")
    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI",
        f"https://dagshub.com/{repo_owner}/{repo_name}.mlflow",
    )

    # Directly configure standard MLflow HTTP Basic Auth (fast, zero timeout)
    os.environ["MLFLOW_TRACKING_USERNAME"] = repo_owner
    os.environ["MLFLOW_TRACKING_PASSWORD"] = token
    mlflow.set_tracking_uri(tracking_uri)

    # Set or create experiment
    mlflow.set_experiment(experiment_name)
    print(f"[MLflow] Connected to DagsHub experiment: '{experiment_name}' at {tracking_uri}")
