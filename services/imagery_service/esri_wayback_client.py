"""
ESRI Wayback client.

GAP / WARNING (see root README.md Gap #3 and PLAN.md Part 3.4):
Bulk-downloading and re-hosting ESRI World Imagery tiles for a commercial
product is very likely a Terms-of-Service violation unless you hold a
proper ArcGIS commercial imagery license. This module is provided for
PROTOTYPE / RESEARCH use only, gated behind USE_ESRI_WAYBACK=false by
default in .env.example. Do not flip that flag to true for anything
customer-facing without first talking to ESRI licensing.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import List, Tuple

import httpx

WAYBACK_CONFIG_URL = os.getenv(
    "ESRI_WAYBACK_CONFIG_URL",
    "https://livingatlas.arcgis.com/wayback/wayback-config.json",
)
TILE_URL_TEMPLATE = (
    "https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/"
    "WMTS/1.0.0/default028mm/MapServer/tile/{release}/{z}/{y}/{x}"
)


@dataclass
class WaybackRelease:
    release_number: int
    release_date: str  # ISO date the imagery basemap was PUBLISHED (not acquired)


def list_releases(client: httpx.Client) -> List[WaybackRelease]:
    """
    Fetch and parse the Wayback releases config. Cache this response yourself
    (it changes rarely) rather than calling it per-request.
    """
    resp = client.get(WAYBACK_CONFIG_URL, timeout=30)
    resp.raise_for_status()
    raw = resp.json()
    # NOTE: the real wayback-config.json schema requires a small amount of
    # parsing glue that depends on ESRI's current JSON shape at fetch time —
    # inspect the live response before trusting this parser in production.
    releases = []
    for item in raw:
        releases.append(
            WaybackRelease(
                release_number=item["releaseNum"],
                release_date=item["releaseDateLabel"],
            )
        )
    return releases


def latlon_to_tile(lat: float, lon: float, zoom: int) -> Tuple[int, int]:
    """Standard slippy-map lat/lon -> tile x/y conversion."""
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.log(math.tan(lat_rad) + 1 / math.cos(lat_rad)) / math.pi) / 2.0 * n)
    return x, y


def fetch_tile(client: httpx.Client, release: int, z: int, x: int, y: int) -> bytes:
    url = TILE_URL_TEMPLATE.format(release=release, z=z, y=y, x=x)
    resp = client.get(url, timeout=30)
    resp.raise_for_status()
    return resp.content


def fetch_aoi_tiles(
    client: httpx.Client,
    release: int,
    center_lat: float,
    center_lon: float,
    zoom: int = 19,
    tile_radius: int = 2,
) -> List[Tuple[int, int, bytes]]:
    """
    Fetch a small grid of tiles around a clicked field-center point.
    tile_radius=2 -> a 5x5 tile grid, which at zoom 19 covers roughly
    150-300m depending on latitude — tune per field-size expectations.

    GAP: no retry/backoff, no rate-limit handling, no caching layer here —
    all of that is expected to live in the calling FastAPI route
    (see app.py) backed by the S3 cache described in PLAN.md Part 9.2.
    """
    cx, cy = latlon_to_tile(center_lat, center_lon, zoom)
    tiles = []
    for dx in range(-tile_radius, tile_radius + 1):
        for dy in range(-tile_radius, tile_radius + 1):
            x, y = cx + dx, cy + dy
            tiles.append((x, y, fetch_tile(client, release, zoom, x, y)))
    return tiles
