"""
Compatibility shim for `app.main:app` redirecting to `backend.main:app`.
"""
from backend.main import app

__all__ = ["app"]
