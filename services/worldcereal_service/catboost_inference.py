"""
CatBoost classification on Presto embeddings (PLAN.md Part 6.3 / Part 8).

This one IS fully runnable once you have (a) a trained/downloaded .cbm model
file and (b) embeddings from presto_inference.py — CatBoost inference itself
has no exotic dependency beyond the `catboost` pip package.
"""
from __future__ import annotations

import os

import numpy as np
from catboost import CatBoostClassifier

CATBOOST_MODEL_PATH = os.getenv("CATBOOST_MODEL_PATH", "/models/catboost/worldcereal_default.cbm")

_model = None


def _load_model() -> CatBoostClassifier:
    global _model
    if _model is None:
        if not os.path.exists(CATBOOST_MODEL_PATH):
            raise FileNotFoundError(
                f"CatBoost model not found at {CATBOOST_MODEL_PATH}. Either "
                "download WorldCereal's default global model from their RDM/"
                "GitHub releases, or train your own via ml_training/ "
                "experiments (see README Gap #10)."
            )
        _model = CatBoostClassifier()
        _model.load_model(CATBOOST_MODEL_PATH)
    return _model


def classify_pixels(embeddings: np.ndarray) -> np.ndarray:
    """
    embeddings: (N_pixels, 128)
    Returns: (N_pixels, num_classes) class probabilities.
    """
    model = _load_model()
    return model.predict_proba(embeddings)


def class_names() -> list:
    model = _load_model()
    return list(model.classes_)
