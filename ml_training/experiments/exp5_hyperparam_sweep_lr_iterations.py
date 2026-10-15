"""
Experiment 5 — hyperparam-sweep-lr-iterations (PLAN.md Part 8.3, row 5)

Grid over learning_rate x iterations with early stopping — a standard
boosting sweep to find best convergence without overfitting.

NOTE: Reduced grid to 4 combinations (from 9) to keep runtime reasonable
on a no-GPU CPU-only machine.
"""
import sys
import os
import itertools

import mlflow
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dagshub_config import init_tracking
from _common import load_reference_dataset, train_val_test_split, log_full_metrics

LEARNING_RATES = [0.01, 0.05, 0.1]
ITERATIONS = [500, 1000]


def run():
    init_tracking("catboost-india-crop-classification")
    X, y, groups, df = load_reference_dataset()
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(X, y)

    label_source = df["source"].iloc[0] if "source" in df.columns else "unknown"

    for lr, n_iter in itertools.product(LEARNING_RATES, ITERATIONS):
        with mlflow.start_run(run_name=f"lr{lr}-iter{n_iter}"):
            params = dict(
                iterations=n_iter,
                learning_rate=lr,
                depth=6,
                loss_function="MultiClass",
                eval_metric="MultiClass",
                early_stopping_rounds=50,
                verbose=False,
            )
            mlflow.log_params(params)
            mlflow.set_tag("label_source", label_source)
            mlflow.set_tag("embedding_source", "handcrafted_fallback")
            model = CatBoostClassifier(**params)
            model.fit(X_train, y_train, eval_set=(X_val, y_val))
            preds = model.predict(X_test)
            log_full_metrics(mlflow, y_test, preds)
            mlflow.log_metric("best_iteration", model.get_best_iteration() or n_iter)


if __name__ == "__main__":
    run()
