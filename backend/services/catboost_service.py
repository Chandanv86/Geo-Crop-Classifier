"""
CatBoost Inference Service
Loads best_model.cbm trained on 24 physical features (spectral vegetation indices,
soil color index, texture roughness) and runs real-time inference on live satellite imagery.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import sobel

from backend.config import settings

logger = logging.getLogger("catboost_service")

# Default agricultural class names in order
DEFAULT_CLASSES = ["bare_soil", "cotton", "mustard", "rice", "sugarcane", "wheat"]


def compute_physical_features(rgb_chip: np.ndarray) -> Dict[str, float]:
    """
    Computes 24 real physical features from an RGB parcel chip.
    rgb_chip shape: (3, H, W) in uint8 or float [0..255]
    """
    r = rgb_chip[0].astype(np.float32)
    g = rgb_chip[1].astype(np.float32)
    b = rgb_chip[2].astype(np.float32)

    # 1. Channel Statistics
    mean_r, std_r = float(np.mean(r)), float(np.std(r))
    mean_g, std_g = float(np.mean(g)), float(np.std(g))
    mean_b, std_b = float(np.mean(b)), float(np.std(b))
    brightness = float(np.mean((r + g + b) / 3.0))

    # 2. Vegetation Indices
    # Visible Atmospherically Resistant Index (VARI): (G - R) / (G + R - B)
    denom_vari = g + r - b
    vari = np.where(np.abs(denom_vari) < 1.0, 0.0, (g - r) / np.where(np.abs(denom_vari) < 1.0, 1.0, denom_vari))
    vari = np.clip(vari, -1.0, 1.0)

    # Green Leaf Index (GLI): (2*G - R - B) / (2*G + R + B)
    denom_gli = np.where(2.0 * g + r + b < 1.0, 1.0, 2.0 * g + r + b)
    gli = np.clip((2.0 * g - r - b) / denom_gli, -1.0, 1.0)

    # Normalized Green-Red Difference Index (NGRDI): (G - R) / (G + R)
    denom_ngrdi = np.where(g + r < 1.0, 1.0, g + r)
    ngrdi = np.clip((g - r) / denom_ngrdi, -1.0, 1.0)

    # Excess Green (ExG) & Excess Red (ExR - Soil index)
    exg = 2.0 * g - r - b
    exr = 1.4 * r - g

    # 3. Soil Specific Indices
    sci = np.clip((r - g) / denom_ngrdi, -1.0, 1.0)
    red_green_ratio = float(np.mean(np.clip(r / (g + 1e-4), 0.0, 10.0)))
    green_blue_ratio = float(np.mean(np.clip(g / (b + 1e-4), 0.0, 10.0)))
    red_blue_ratio = float(np.mean(np.clip(r / (b + 1e-4), 0.0, 10.0)))

    # 4. Textural & Furrow Roughness
    grad_x = sobel(r, axis=0)
    grad_y = sobel(r, axis=1)
    texture_roughness = float(np.mean(np.hypot(grad_x, grad_y)))
    furrow_variance = float(np.var(grad_x) + np.var(grad_y))
    canopy_homogeneity = float(1.0 / (1.0 + texture_roughness))

    return {
        "mean_r": mean_r,
        "mean_g": mean_g,
        "mean_b": mean_b,
        "std_r": std_r,
        "std_g": std_g,
        "std_b": std_b,
        "brightness": brightness,
        "vari_mean": float(np.mean(vari)),
        "vari_std": float(np.std(vari)),
        "vari_p10": float(np.percentile(vari, 10)),
        "vari_p50": float(np.percentile(vari, 50)),
        "vari_p90": float(np.percentile(vari, 90)),
        "gli_mean": float(np.mean(gli)),
        "gli_std": float(np.std(gli)),
        "ngrdi_mean": float(np.mean(ngrdi)),
        "exg_mean": float(np.mean(exg)),
        "exr_mean": float(np.mean(exr)),
        "soil_color_index": float(np.mean(sci)),
        "red_green_ratio": red_green_ratio,
        "green_blue_ratio": green_blue_ratio,
        "red_blue_ratio": red_blue_ratio,
        "texture_roughness": texture_roughness,
        "furrow_variance": furrow_variance,
        "canopy_homogeneity": canopy_homogeneity,
    }


class CatBoostModelService:
    def __init__(self):
        self._model = None
        self._feature_names: List[str] = []
        self._loaded = False

    def load(self):
        if self._loaded:
            return

        model_path = settings.CATBOOST_MODEL_PATH
        feature_path = settings.FEATURE_NAMES_PATH

        if feature_path.exists():
            with open(feature_path, "r", encoding="utf-8") as f:
                self._feature_names = json.load(f)

        if model_path.exists():
            try:
                from catboost import CatBoostClassifier

                model = CatBoostClassifier()
                model.load_model(str(model_path))
                self._model = model
                self._loaded = True
                logger.info(f"Loaded CatBoost model from {model_path}")
            except Exception as e:
                logger.warning(f"Failed to load CatBoost model: {e}")
        else:
            logger.warning(f"CatBoost model file not found at {model_path}")

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def predict_field(
        self,
        field_bbox: Tuple[float, float, float, float],
        year: int = 2024,
        rgb_chip: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Runs real-time prediction on a field.
        If rgb_chip is not passed, fetches live high-resolution satellite imagery pixels
        for field_bbox and extracts 24 physical remote sensing features.
        """
        self.load()
        provenance = "Live High-Resolution Satellite Pixels"

        # If no rgb_chip provided, fetch live satellite imagery chip for this bbox
        if rgb_chip is None or rgb_chip.shape[0] < 3:
            try:
                from backend.services.imagery_service import imagery_service
                chip, _ = imagery_service.get_rgb_chip_for_bbox(field_bbox)
                if chip is not None and chip.shape[0] >= 3:
                    rgb_chip = chip
            except Exception as e:
                logger.debug(f"Live satellite chip extraction failed: {e}")

        if rgb_chip is not None and rgb_chip.shape[0] >= 3:
            features_dict = compute_physical_features(rgb_chip)
        else:
            logger.error(f"Failed to fetch live satellite imagery for bbox {field_bbox}")
            raise Exception("Imagery extraction failed. Cannot perform classification without satellite data.")

        if self._model is not None and self._feature_names:
            try:
                # Build feature vector in exact order expected by CatBoost
                feature_vec = np.array([[features_dict.get(fn, 0.0) for fn in self._feature_names]], dtype=np.float32)
                probs = self._model.predict_proba(feature_vec)[0]
                classes = list(self._model.classes_)
                best_idx = int(np.argmax(probs))
                predicted_class = str(classes[best_idx])
                confidence = float(probs[best_idx])
                all_probs = {str(c): float(p) for c, p in zip(classes, probs)}
            except Exception as e:
                logger.error(f"Inference error with CatBoost model: {e}")
                raise Exception(f"CatBoost inference failed: {e}")
        else:
            raise Exception("CatBoost model is not loaded. Cannot perform prediction.")

        display_features = {
            "VARI (Vegetation Index)": round(features_dict["vari_mean"], 3),
            "Soil Color Index (SCI)": round(features_dict["soil_color_index"], 3),
            "Furrow Roughness (Sobel)": round(features_dict["texture_roughness"], 1),
            "Canopy Homogeneity": round(features_dict["canopy_homogeneity"], 3),
            "Green Leaf Index (GLI)": round(features_dict["gli_mean"], 3),
            "Visual Brightness": round(features_dict["brightness"], 1),
        }

        return {
            "class": predicted_class,
            "confidence": round(confidence, 2),
            "probabilities": all_probs,
            "features": display_features,
            "all_features": {k: round(v, 4) for k, v in features_dict.items()},
            "provenance": provenance,
        }


catboost_service = CatBoostModelService()
