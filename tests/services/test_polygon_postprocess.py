"""
Another dependency-light, actually-runnable test — simplify_and_validate()
only needs geopandas/shapely, no ML checkpoints.
"""
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "services", "segmentation_service"))

from polygon_postprocess import simplify_and_validate


def test_simplify_and_validate_returns_valid_polygon():
    square_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[76.80, 29.50], [76.81, 29.50], [76.81, 29.51], [76.80, 29.51], [76.80, 29.50]]],
                },
            }
        ],
    }
    result = simplify_and_validate(square_geojson, tolerance_m=1.0)
    assert result["features"][0]["geometry"]["type"] == "Polygon"
