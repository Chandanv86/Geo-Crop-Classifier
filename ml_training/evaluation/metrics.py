"""
Standalone evaluation utilities — calibration check (PLAN.md Part 8.4),
used AFTER picking a best model from experiments/, since your aggregation
layer (worldcereal_service/aggregation.py) directly depends on probability
values being well-calibrated, not just argmax being correct.
"""
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss


def per_class_brier_score(y_true: np.ndarray, y_proba: np.ndarray, class_names: list) -> dict:
    """
    y_true: (N,) integer class labels
    y_proba: (N, C) predicted probabilities
    Lower Brier score = better calibration for that class.
    """
    scores = {}
    for idx, name in enumerate(class_names):
        binary_true = (y_true == idx).astype(int)
        scores[name] = brier_score_loss(binary_true, y_proba[:, idx])
    return scores


def reliability_diagram_data(y_true: np.ndarray, y_proba_winning_class: np.ndarray, n_bins: int = 10):
    """
    Returns (mean_predicted_value, fraction_of_positives) suitable for
    plotting a reliability diagram — plot this yourself with matplotlib,
    intentionally not baked in here to keep this module dependency-light.
    """
    return calibration_curve(y_true, y_proba_winning_class, n_bins=n_bins)
