"""
Shim package so `uvicorn app.main:app` works out of the box.
"""
from backend.main import app

__all__ = ["app"]
