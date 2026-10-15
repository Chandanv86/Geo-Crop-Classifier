"""
Experiment 8 — regional-split-cross-validation (PLAN.md Part 8.3, row 8)

Instead of a random k-fold (which overestimates accuracy due to spatial
autocorrelation — nearby fields look similar, a classic geospatial-ML
pitfall), this splits by GEOGRAPHY: train on North Indian states, validate
on South Indian states, and vice versa. This is the most honest estimate of
true spatial generalization in the whole experiment suite.
"""
import sys
import os

import mlflow
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dagshub_config import init_tracking
from _common import load_reference_dataset, log_full_metrics

BASE_PARAMS = dict(iterations=1000, depth=6, learning_rate=0.03, loss_function="MultiClass", verbose=False)

# These match the actual state values in our generated reference_data
NORTH_STATES = ["Punjab", "Haryana", "Uttar Pradesh", "Rajasthan"]
SOUTH_STATES = ["Karnataka", "Tamil Nadu", "Andhra Pradesh", "Telangana"]


def run():
    init_tracking("catboost-india-crop-classification")
    X, y, groups, df = load_reference_dataset()
    if groups is None:
        raise ValueError(
            "reference_data must include a 'state' column for this "
            "spatial-blocked CV experiment — see reference_data/README.md."
        )

    label_source = df["source"].iloc[0] if "source" in df.columns else "unknown"

    for train_states, test_states, label in [
        (NORTH_STATES, SOUTH_STATES, "train_north_test_south"),
        (SOUTH_STATES, NORTH_STATES, "train_south_test_north"),
    ]:
        train_mask = df["state"].isin(train_states).values
        test_mask = df["state"].isin(test_states).values

        if train_mask.sum() < 10 or test_mask.sum() < 10:
            print(f"Skipping {label}: too few samples (train={train_mask.sum()}, test={test_mask.sum()})")
            continue

        with mlflow.start_run(run_name=f"regional-spatial-cv-{label}"):
            mlflow.log_params({**BASE_PARAMS, "cv_strategy": "spatial_blocked", "split": label})
            mlflow.set_tag("label_source", label_source)
            mlflow.set_tag("embedding_source", "handcrafted_fallback")
            model = CatBoostClassifier(**BASE_PARAMS)
            model.fit(X[train_mask], y[train_mask])
            preds = model.predict(X[test_mask])
            log_full_metrics(mlflow, y[test_mask], preds)


if __name__ == "__main__":
    run()
