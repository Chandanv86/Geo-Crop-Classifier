"""
Common cleanup applied to a polygon regardless of which tier produced it
(PLAN.md Part 5).
"""
from __future__ import annotations

import geopandas as gpd
from shapely.geometry import shape


def _compute_utm_crs(geom):
    """Compute UTM CRS from geometry centroid.

    Uses manual EPSG code calculation instead of geopandas.estimate_utm_crs(),
    which raises 'RuntimeError: Unable to determine UTM CRS' on some valid
    geometries (a pyproj/geopandas edge case encountered during debugging).
    """
    lon, lat = geom.centroid.x, geom.centroid.y
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        raise ValueError(
            f"Polygon centroid ({lon}, {lat}) is not valid lon/lat — the "
            "geometry may still be in pixel coords or a projected CRS, "
            "not EPSG:4326 as expected."
        )
    utm_zone = int((lon + 180) / 6) + 1
    epsg_code = 32600 + utm_zone if lat >= 0 else 32700 + utm_zone
    return f"EPSG:{epsg_code}"


def simplify_and_validate(geojson: dict, tolerance_m: float = 1.0) -> dict:
    """
    Reprojects to UTM, simplifies (Douglas-Peucker) by `tolerance_m` meters,
    validates topology, reprojects back to EPSG:4326.
    """
    geom = shape(geojson["features"][0]["geometry"])
    gdf = gpd.GeoDataFrame({"geometry": [geom]}, crs="EPSG:4326")
    # Manual UTM CRS computation — see _compute_utm_crs docstring for why
    # we don't use gdf.estimate_utm_crs() here.
    utm_crs = _compute_utm_crs(geom)
    gdf_utm = gdf.to_crs(utm_crs)
    gdf_utm["geometry"] = gdf_utm.geometry.simplify(tolerance_m)
    gdf_utm["geometry"] = gdf_utm.geometry.buffer(0)  # cheap fix for minor self-intersections
    gdf_clean = gdf_utm.to_crs("EPSG:4326")

    out = dict(geojson)
    out["features"][0]["geometry"] = gdf_clean.geometry.iloc[0].__geo_interface__
    return out


def regularize_orthogonal(geojson: dict) -> dict:
    """
    GAP: true edge-orthogonalization ("regularize()" as available in the
    samgeo package for SAM masks) is NOT reimplemented here — call
    `samgeo`'s own regularize utility on the raw mask BEFORE vectorizing if
    you need this, or integrate a library such as `edgy` / a min-area-rect-
    based heuristic. Left as a stub because a naive implementation here
    would silently produce worse geometry than samgeo's, and this project
    should not fake precision it does not have.
    """
    raise NotImplementedError("See docstring — use samgeo's built-in regularize() upstream of this function.")
