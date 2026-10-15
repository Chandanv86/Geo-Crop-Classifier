"""
Experiment 4 — hyperparam-sweep-depth (PLAN.md Part 8.3, row 4)

Sweeps tree depth (4, 6, 8, 10). Deeper trees = more capacity but overfitting
risk on a small India dataset — this experiment finds the sweet spot.
Logs each depth as its own MLflow run under the same experiment so they're
directly comparable in the DagsHub UI.
"""
import sys
import os

import mlflow
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dagshub_config import init_tracking
from _common import load_reference_dataset, train_val_test_split, log_full_metrics

DEPTHS_TO_TRY = [4, 6, 8, 10]


def run():
    init_tracking("catboost-india-crop-classification")
    X, y, groups, df = load_reference_dataset()
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(X, y)

    label_source = df["source"].iloc[0] if "source" in df.columns else "unknown"

    for depth in DEPTHS_TO_TRY:
        with mlflow.start_run(run_name=f"hyperparam-sweep-depth-{depth}"):
            params = dict(iterations=1000, depth=depth, learning_rate=0.03, loss_function="MultiClass", verbose=False)
            mlflow.log_params(params)
            mlflow.set_tag("label_source", label_source)
            mlflow.set_tag("embedding_source", "handcrafted_fallback")
            model = CatBoostClassifier(**params)
            model.fit(X_train, y_train, eval_set=(X_val, y_val))
            preds = model.predict(X_test)
            log_full_metrics(mlflow, y_test, preds)


if __name__ == "__main__":
    run()
