"""
Bhuvan (ISRO NRSC) imagery client — STUB.

GAP (README Gap #4): Bhuvan's API access model is NOT a simple public REST
API for most high-resolution layers. Cartosat-based high-res imagery
generally requires:
  1. Registering an account at bhuvan.nrsc.gov.in
  2. Requesting access to specific data products (approval is manual and can
     take days/weeks for some layers)
  3. Using their WMS/WFS endpoints with the granted credentials, whose exact
     layer names and auth flow are NOT stable/documented enough to hardcode
     confidently in this scaffold.

This file defines the INTERFACE your imagery_service expects so that
swapping providers (ESRI -> Bhuvan -> Sentinel-2) is a drop-in change, but
the actual request-building logic below is a placeholder you must complete
once you have real Bhuvan credentials and have inspected their live WMS
GetCapabilities response.
"""
from __future__ import annotations

import os
from typing import Tuple

import httpx

BHUVAN_USERNAME = os.getenv("BHUVAN_USERNAME")
BHUVAN_PASSWORD = os.getenv("BHUVAN_PASSWORD")


def fetch_field_imagery(bbox: Tuple[float, float, float, float]) -> bytes:
    """
    bbox = (minx, miny, maxx, maxy) in EPSG:4326.

    NOT IMPLEMENTED — raises until you fill in the real WMS/WFS call.
    """
    if not BHUVAN_USERNAME or not BHUVAN_PASSWORD:
        raise RuntimeError(
            "Bhuvan credentials missing. Register at bhuvan.nrsc.gov.in, "
            "request access to the Cartosat imagery layer you need, then set "
            "BHUVAN_USERNAME / BHUVAN_PASSWORD in .env. This client's request "
            "logic itself is still a stub (see module docstring)."
        )
    raise NotImplementedError(
        "Bhuvan WMS/WFS call not implemented in this scaffold — inspect the "
        "live GetCapabilities XML for your approved layer and implement the "
        "request here."
    )
