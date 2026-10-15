"""
Experiment 7 — feature-ablation-embedding-vs-handcrafted (PLAN.md Part 8.3, row 7)

Compares full 128-dim features vs subsets to understand which feature groups
contribute most. Since we're using handcrafted features (not real Presto),
we ablate by feature group: spectral indices only, SAR only, combined.
"""
import sys
import os

import mlflow
import numpy as np
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dagshub_config import init_tracking
from _common import load_reference_dataset, train_val_test_split, log_full_metrics

BASE_PARAMS = dict(iterations=1000, depth=6, learning_rate=0.03, loss_function="MultiClass", verbose=False)

# Feature group indices (matching presto_inference.py's layout):
# 0-47: S2 spectral indices (NDVI, NDWI, NDVI-RE, EVI monthly)
# 48-69: spectral statistics (NDVI stats, NDWI stats)
# 70-105: SAR features (VV, VH, ratio monthly)
# 106-117: SAR stats + cross-sensor + band ratios + autocorr
FEATURE_GROUPS = {
    "spectral_only": list(range(0, 70)),
    "sar_only": list(range(70, 118)),
    "all_features": list(range(0, 128)),
}


def run():
    init_tracking("catboost-india-crop-classification")
    X, y, groups, df = load_reference_dataset()

    label_source = df["source"].iloc[0] if "source" in df.columns else "unknown"

    for variant, feat_indices in FEATURE_GROUPS.items():
        X_variant = X[:, feat_indices]
        X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(X_variant, y)
        with mlflow.start_run(run_name=f"feature-ablation-{variant}"):
            mlflow.log_params({**BASE_PARAMS, "feature_variant": variant,
                               "n_features": len(feat_indices)})
            mlflow.set_tag("label_source", label_source)
            mlflow.set_tag("embedding_source", "handcrafted_fallback")
            model = CatBoostClassifier(**BASE_PARAMS)
            model.fit(X_train, y_train, eval_set=(X_val, y_val))
            preds = model.predict(X_test)
            log_full_metrics(mlflow, y_test, preds)


if __name__ == "__main__":
    run()
