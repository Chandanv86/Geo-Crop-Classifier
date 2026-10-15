"""
Pixel-level probabilities -> single field-level label + confidence.
Implements PLAN.md Part 7's recommended strategy: erosion (drop boundary/
mixed pixels) + confidence-weighted probability averaging + a separate,
human-readable "pixel agreement %" uncertainty metric.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from scipy.ndimage import binary_erosion


@dataclass
class FieldPrediction:
    class_name: str
    class_index: int
    confidence: float           # aggregated probability of the winning class
    pixel_agreement: float      # fraction of (interior) pixels whose own argmax matches
    n_pixels_used: int
    flagged_uncertain: bool


def aggregate_field_prediction(
    pixel_probs: np.ndarray,           # (H, W, C) or (N, C) if mask already applied
    field_mask: np.ndarray,            # (H, W) boolean, True = inside field polygon
    class_names: List[str],
    agreement_threshold: float = 0.60,
    erosion_iterations: int = 1,
) -> FieldPrediction:
    """
    Step 1: erode field_mask to drop boundary/mixed pixels.
    Step 2: confidence-weighted average of remaining pixels' probability
            vectors (weight_i = max_c p_i,c).
    Step 3: winning class = argmax of the aggregated vector.
    Step 4: pixel_agreement = fraction of interior pixels whose OWN argmax
            equals the winning class.
    Step 5: flag as uncertain if pixel_agreement < agreement_threshold.
    """
    interior_mask = binary_erosion(field_mask, iterations=erosion_iterations)
    if interior_mask.sum() == 0:
        # Field too small for erosion to leave anything — fall back to the
        # full (un-eroded) mask rather than failing outright.
        interior_mask = field_mask

    interior_probs = pixel_probs[interior_mask]  # (N_interior, C)
    if interior_probs.shape[0] == 0:
        raise ValueError("No pixels found inside field_mask — check mask/probs alignment.")

    weights = interior_probs.max(axis=1)  # confidence-weighting, Part 7 Strategy 3
    weighted_sum = (interior_probs * weights[:, None]).sum(axis=0)
    aggregated = weighted_sum / weights.sum()

    winning_idx = int(aggregated.argmax())
    per_pixel_argmax = interior_probs.argmax(axis=1)
    agreement = float((per_pixel_argmax == winning_idx).mean())

    return FieldPrediction(
        class_name=class_names[winning_idx],
        class_index=winning_idx,
        confidence=float(aggregated[winning_idx]),
        pixel_agreement=agreement,
        n_pixels_used=int(interior_probs.shape[0]),
        flagged_uncertain=agreement < agreement_threshold,
    )
