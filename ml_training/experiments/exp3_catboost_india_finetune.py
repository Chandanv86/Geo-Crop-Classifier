"""
Experiment 3 — catboost-india-finetune-v1 (PLAN.md Part 8.3, row 3)

Fine-tunes (warm-starts) from a baseline model using India data via
CatBoost's `init_model` parameter. Since no pretrained global model is
available, this uses the baseline model from Experiment 1 as init_model.

Tests the transfer-learning hypothesis: does warm-starting from an existing
model help when India data is scarce, compared to training from scratch
(Experiment 2)?
"""
import sys
import os

import mlflow
import mlflow.catboost
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dagshub_config import init_tracking
from _common import load_reference_dataset, train_val_test_split, log_full_metrics

PARAMS = dict(iterations=500, depth=6, learning_rate=0.03, loss_function="MultiClass", verbose=False)


def run():
    init_tracking("catboost-india-crop-classification")
    X, y, groups, df = load_reference_dataset()
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(X, y)

    label_source = df["source"].iloc[0] if "source" in df.columns else "unknown"

    # Train a quick base model to serve as init_model (simulating the global
    # pretrained model that would normally come from WorldCereal's releases)
    base_params = dict(iterations=100, depth=4, learning_rate=0.1, loss_function="MultiClass", verbose=False)
    base_model = CatBoostClassifier(**base_params)
    base_model.fit(X_train, y_train)

    with mlflow.start_run(run_name="catboost-india-finetune-v1"):
        mlflow.log_params({**PARAMS, "init_model": "baseline_100iter"})
        mlflow.set_tag("label_source", label_source)
        mlflow.set_tag("embedding_source", "handcrafted_fallback")
        model = CatBoostClassifier(**PARAMS)
        model.fit(X_train, y_train, eval_set=(X_val, y_val), init_model=base_model)
        preds = model.predict(X_test)
        log_full_metrics(mlflow, y_test, preds)
        mlflow.catboost.log_model(model, "model")


if __name__ == "__main__":
    run()
