"""
Experiment 9 — temporal-robustness-test (PLAN.md Part 8.3, row 9)

Trains on one year's reference data (e.g. 2022-2023) and tests on a
different year (e.g. 2024) to check robustness to year-to-year weather
variation — does the best model from Experiments 1-8 generalize across
seasons, or is it secretly overfit to one year's rainfall pattern?
"""
import sys
import os

import mlflow
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dagshub_config import init_tracking
from _common import load_reference_dataset, log_full_metrics

BEST_PARAMS_SO_FAR = dict(iterations=1000, depth=6, learning_rate=0.03, loss_function="MultiClass", verbose=False)
TRAIN_YEARS = [2022, 2023]
TEST_YEAR = 2024


def run():
    init_tracking("catboost-india-crop-classification")
    X, y, groups, df = load_reference_dataset()
    if "survey_year" not in df.columns:
        raise ValueError(
            "reference_data must include a 'survey_year' column for this "
            "temporal-robustness experiment — see reference_data/README.md."
        )

    label_source = df["source"].iloc[0] if "source" in df.columns else "unknown"

    train_mask = df["survey_year"].isin(TRAIN_YEARS).values
    test_mask = (df["survey_year"] == TEST_YEAR).values

    if train_mask.sum() < 10 or test_mask.sum() < 10:
        print(f"Skipping: too few samples (train={train_mask.sum()}, test={test_mask.sum()})")
        return

    with mlflow.start_run(run_name="temporal-robustness-test"):
        mlflow.log_params({**BEST_PARAMS_SO_FAR, "train_years": str(TRAIN_YEARS), "test_year": TEST_YEAR})
        mlflow.set_tag("label_source", label_source)
        mlflow.set_tag("embedding_source", "handcrafted_fallback")
        model = CatBoostClassifier(**BEST_PARAMS_SO_FAR)
        model.fit(X[train_mask], y[train_mask])
        preds = model.predict(X[test_mask])
        log_full_metrics(mlflow, y[test_mask], preds)


if __name__ == "__main__":
    run()
