"""
Actually-runnable unit test (no external deps, no checkpoints needed) for
worldcereal_service/aggregation.py — the one piece of core logic in this
scaffold with zero external dependencies, so it's a good example of "this
part really works, verify it yourself."

Run with: pytest tests/services/test_aggregation.py
"""
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "services", "worldcereal_service"))

import numpy as np
from aggregation import aggregate_field_prediction


def test_aggregate_field_prediction_homogeneous_field():
    # A 5x5 field, entirely "wheat" (class 0) with high confidence everywhere.
    h, w, c = 5, 5, 3
    probs = np.zeros((h, w, c))
    probs[:, :, 0] = 0.9
    probs[:, :, 1] = 0.05
    probs[:, :, 2] = 0.05

    mask = np.ones((h, w), dtype=bool)
    result = aggregate_field_prediction(probs, mask, class_names=["wheat", "mustard", "rice"])

    assert result.class_name == "wheat"
    assert result.pixel_agreement == 1.0
    assert result.flagged_uncertain is False


def test_aggregate_field_prediction_mixed_field_flags_uncertainty():
    # A field where half the pixels look like wheat, half like mustard —
    # simulating a bad boundary that merged two real fields.
    h, w, c = 4, 4, 2
    probs = np.zeros((h, w, c))
    probs[:2, :, 0] = 0.8  # top half: wheat
    probs[:2, :, 1] = 0.2
    probs[2:, :, 0] = 0.2  # bottom half: mustard
    probs[2:, :, 1] = 0.8

    mask = np.ones((h, w), dtype=bool)
    result = aggregate_field_prediction(probs, mask, class_names=["wheat", "mustard"], agreement_threshold=0.6)

    assert result.flagged_uncertain is True
    assert 0.4 <= result.pixel_agreement <= 0.6
