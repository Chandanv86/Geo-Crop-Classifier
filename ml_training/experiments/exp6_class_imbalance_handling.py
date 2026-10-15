"""
Experiment 6 — class-imbalance-handling (PLAN.md Part 8.3, row 6)

India's crop distribution is imbalanced (wheat/rice dominate, minor crops
like millets/pulses are rare). Tests `auto_class_weights='Balanced'` against
the unweighted baseline from Experiment 2/3, checking specifically whether
minor-crop recall improves WITHOUT tanking majority-crop precision.
"""
import sys
import os

import mlflow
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

    for weighting in [None, "Balanced", "SqrtBalanced"]:
        run_name = f"class-imbalance-{weighting or 'none'}"
        with mlflow.start_run(run_name=run_name):
            params = dict(BASE_PARAMS)
            if weighting:
                params["auto_class_weights"] = weighting
            mlflow.log_params(params)
            mlflow.set_tag("label_source", label_source)
            mlflow.set_tag("embedding_source", "handcrafted_fallback")
            model = CatBoostClassifier(**params)
            model.fit(X_train, y_train, eval_set=(X_val, y_val))
            preds = model.predict(X_test)
            log_full_metrics(mlflow, y_test, preds)


if __name__ == "__main__":
    run()
