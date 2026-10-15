"""
Experiment 2 — catboost-india-scratch-v1 (PLAN.md Part 8.3, row 2)

Train CatBoost from scratch on India reference data only, default-ish
hyperparameters. Tests whether a from-scratch India-only model beats the
global baseline, or whether India data is currently too small for that.
"""
import sys
import os

import mlflow
import mlflow.catboost
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dagshub_config import init_tracking
from _common import load_reference_dataset, train_val_test_split, log_full_metrics

PARAMS = dict(iterations=1000, depth=6, learning_rate=0.03, loss_function="MultiClass", verbose=False)


def run():
    init_tracking("catboost-india-crop-classification")
    X, y, groups, df = load_reference_dataset()
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(X, y)

    label_source = df["source"].iloc[0] if "source" in df.columns else "unknown"

    with mlflow.start_run(run_name="catboost-india-scratch-v1"):
        mlflow.log_params(PARAMS)
        mlflow.set_tag("label_source", label_source)
        mlflow.set_tag("embedding_source", "handcrafted_fallback")
        model = CatBoostClassifier(**PARAMS)
        model.fit(X_train, y_train, eval_set=(X_val, y_val))
        preds = model.predict(X_test)
        log_full_metrics(mlflow, y_test, preds)
        mlflow.catboost.log_model(model, "model")


if __name__ == "__main__":
    run()
