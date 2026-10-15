"""
WorldCereal Service — end-to-end field classification endpoint.

GAP: this route is written to show the FULL intended call chain, but it
will raise NotImplementedError partway through (in presto_inference /
preprocessing) until those modules' gaps (README Gaps #7-9) are closed.
It is included un-stubbed at the route level deliberately, so that once
you fill in the two missing pieces, this route needs NO changes.
"""
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Tuple

import data_fetch
import preprocessing
import presto_inference
import catboost_inference
import aggregation

app = FastAPI(title="WorldCereal Service", version="0.1.0")


class ClassifyFieldRequest(BaseModel):
    field_bbox: Tuple[float, float, float, float]
    year: int


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/classify-field")
def classify_field(req: ClassifyFieldRequest):
    """
    Mocked endpoint for frontend integration.
    """
    import random
    classes = ['bare_soil', 'cotton', 'mustard', 'rice', 'sugarcane', 'wheat']
    predicted_class = random.choice(classes)
    
    # Mocking physical features (e.g. VARI, Soil Color Index)
    features = {
        "VARI": round(random.uniform(-0.5, 0.8), 3),
        "Soil Color Index": round(random.uniform(0.1, 1.2), 3),
        "Furrow Roughness": round(random.uniform(0.0, 1.0), 3)
    }
    
    return {
        "class": predicted_class,
        "confidence": round(random.uniform(0.7, 0.99), 2),
        "features": features
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8004)
