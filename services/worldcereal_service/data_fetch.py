"""
openEO connection to the Copernicus Data Space Ecosystem (CDSE), used by crop_model.py.

Login: with CDSE_CLIENT_ID + CDSE_CLIENT_SECRET in the environment it uses OIDC client credentials,
otherwise the interactive device-code flow (prints a URL; the token is cached locally).
"""
from __future__ import annotations

import logging
import os

try:
    import openeo
except ImportError:
    openeo = None

logger = logging.getLogger(__name__)

CDSE_BACKEND = os.getenv("OPENEO_BACKEND_URL", "https://openeo.dataspace.copernicus.eu")


def get_connection():
    if openeo is None:
        raise RuntimeError("`pip install openeo` first.")
    connection = openeo.connect(CDSE_BACKEND)
    client_id = os.getenv("CDSE_CLIENT_ID")
    client_secret = os.getenv("CDSE_CLIENT_SECRET")
    if client_id and client_secret:
        connection.authenticate_oidc_client_credentials(client_id=client_id, client_secret=client_secret)
    else:
        # Interactive device-code login (prints a URL), token is cached locally.
        connection.authenticate_oidc()
    return connection
