"""
Experiment 10 — ordered-boosting-vs-plain (PLAN.md Part 8.3, row 10)

Compares CatBoost's boosting_type='Ordered' (default, theoretically better
for small/medium datasets — reduces target leakage via CatBoost's
permutation-based residual estimation) against 'Plain' (faster, sometimes
better for large datasets).
"""
import sys
import os

import mlflow
import mlflow.catboost
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dagshub_config import init_tracking
from _common import load_reference_dataset, train_val_test_split, log_full_metrics

BASE_PARAMS = dict(iterations=1000, depth=6, learning_rate=0.03, loss_function="MultiClass", verbose=False)


def run():
    init_tracking("catboost-india-crop-classification")
    X, y, groups, df = load_reference_dataset()
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(X, y)

    label_source = df["source"].iloc[0] if "source" in df.columns else "unknown"

    for boosting_type in ["Ordered", "Plain"]:
        with mlflow.start_run(run_name=f"boosting-type-{boosting_type.lower()}"):
            params = dict(BASE_PARAMS, boosting_type=boosting_type)
            mlflow.log_params(params)
            mlflow.set_tag("label_source", label_source)
            mlflow.set_tag("embedding_source", "handcrafted_fallback")
            model = CatBoostClassifier(**params)
            model.fit(X_train, y_train, eval_set=(X_val, y_val))
            preds = model.predict(X_test)
            log_full_metrics(mlflow, y_test, preds)
            mlflow.catboost.log_model(model, "model")


if __name__ == "__main__":
    run()
