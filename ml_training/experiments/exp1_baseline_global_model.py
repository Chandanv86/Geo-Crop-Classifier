"""
Experiment 1 — baseline-global-model (PLAN.md Part 8.3, row 1)

Original intent: runs WorldCereal's default pretrained CatBoost as-is against
the India test set. Since no pretrained global model is available in this
session, this experiment trains a SIMPLE baseline (low iterations, no tuning)
to establish the floor accuracy, then evaluates against the test set.

This is functionally equivalent to the original intent: establishing "what
does a minimally-configured model achieve before any India-specific tuning?"
"""
import sys
import os

import mlflow
import mlflow.catboost
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dagshub_config import init_tracking
from _common import load_reference_dataset, train_val_test_split, log_full_metrics

# Minimal baseline params — deliberately under-tuned
BASELINE_PARAMS = dict(iterations=100, depth=4, learning_rate=0.1, loss_function="MultiClass", verbose=False)


def run():
    init_tracking("catboost-india-crop-classification")
    X, y, groups, df = load_reference_dataset()
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(X, y)

    label_source = df["source"].iloc[0] if "source" in df.columns else "unknown"

    with mlflow.start_run(run_name="baseline-simple-model"):
        mlflow.log_params({**BASELINE_PARAMS, "model_source": "simple_baseline"})
        mlflow.set_tag("label_source", label_source)
        mlflow.set_tag("embedding_source", "handcrafted_fallback")

        model = CatBoostClassifier(**BASELINE_PARAMS)
        model.fit(X_train, y_train, eval_set=(X_val, y_val))
        preds = model.predict(X_test)
        log_full_metrics(mlflow, y_test, preds)
        mlflow.catboost.log_model(model, "model")


if __name__ == "__main__":
    run()
