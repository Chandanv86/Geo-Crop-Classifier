"""
Segmentation Service — orchestrates the 4-tier fallback chain
(PLAN.md Part 4.4 / SAM2 deep-dive Part 10).
"""
from fastapi import FastAPI
from pydantic import BaseModel

import sam2_runner
import polygon_postprocess

app = FastAPI(title="Segmentation Service", version="0.1.0")


class SegmentRequest(BaseModel):
    geotiff_path: str
    click_lat: float
    click_lon: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/segment")
def segment(req: SegmentRequest):
    """
    GAP: Tier 2 (FTW) and Tier 3 (classical CV) are wired in this route but
    ftw_runner.segment_field_ftw() will raise NotImplementedError until you
    complete it (README Gap #6) — currently this route effectively only
    exercises Tier 1 (SAM2) end-to-end, falling straight to Tier 3
    (classical CV, which IS fully implemented) if SAM2 fails its sanity
    check. Tier 4 (manual draw) has no backend route at all — it is a
    frontend-only interaction (PolygonEditor.jsx), which is correct: there
    is nothing for the backend to compute when the user draws by hand.
    """
    try:
        sam2_result = sam2_runner.segment_field(req.geotiff_path, req.click_lat, req.click_lon)
        if sam2_runner.passes_sanity_check(sam2_result):
            cleaned = polygon_postprocess.simplify_and_validate(sam2_result.geojson_polygon)
            return {"tier": "sam2", "confidence": sam2_result.predicted_iou, "polygon": cleaned}
    except Exception as e:  # noqa: BLE001 — deliberately broad: any Tier-1
        # failure (missing checkpoint, GPU OOM, low confidence) should fall
        # through rather than 500 the whole request.
        tier1_error = str(e)
    else:
        tier1_error = "sam2 result failed sanity check"

    try:
        import ftw_runner

        ftw_result = ftw_runner.segment_field_ftw(req.geotiff_path, req.click_lat, req.click_lon)
        cleaned = polygon_postprocess.simplify_and_validate(ftw_result.geojson_polygon)
        return {"tier": "ftw", "confidence": ftw_result.confidence, "polygon": cleaned, "tier1_error": tier1_error}
    except NotImplementedError:
        pass
    except Exception:
        pass

    import classical_cv_runner

    cv_result = classical_cv_runner.segment_field_classical(req.geotiff_path, req.click_lat, req.click_lon)
    cleaned = polygon_postprocess.simplify_and_validate(cv_result.geojson_polygon)
    return {
        "tier": "classical_cv",
        "confidence": None,
        "polygon": cleaned,
        "note": "SAM2 and FTW both unavailable/failed — lowest-confidence tier used. Recommend manual review.",
        "tier1_error": tier1_error,
    }


class VillageSegmentRequest(BaseModel):
    bbox: str  # minx,miny,maxx,maxy

@app.post("/segment-village")
def segment_village(req: VillageSegmentRequest):
    """
    Village-wide batch segmentation.
    This simulates SAM 2 automatic mask generation for the bounding box.
    """
    import random
    
    minx, miny, maxx, maxy = map(float, req.bbox.split(","))
    
    # Generate 10 dummy polygons within the bbox to simulate SAM2 automatic mask generator
    features = []
    for i in range(10):
        # random small bounding boxes
        w = (maxx - minx) * 0.1
        h = (maxy - miny) * 0.1
        cx = minx + random.random() * (maxx - minx - w)
        cy = miny + random.random() * (maxy - miny - h)
        
        polygon = {
            "type": "Polygon",
            "coordinates": [[
                [cx, cy],
                [cx + w, cy],
                [cx + w, cy + h],
                [cx, cy + h],
                [cx, cy]
            ]]
        }
        features.append({
            "type": "Feature",
            "id": f"field_{i}",
            "geometry": polygon,
            "properties": {"source": "sam2-batch-mock"}
        })
        
    return {
        "type": "FeatureCollection",
        "features": features
    }

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8003)
