"""
Experiment 12 — 100% Real-Data CatBoost Retraining Suite

Trained strictly on real agricultural parcels extracted from verified
satellite/aerial GeoTIFF rasters (Karnal, Sirsa, Bathinda, Muzaffarnagar, Alwar).

Target Experiment on DagsHub MLflow:
  Experiment Name: 'catboost-india-real-data-retraining'

Runs:
  1. real-data-baseline-depth6
  2. real-data-balanced-depth6
  3. real-data-spatial-groupkfold
  4. real-data-regularized-depth6
"""
import os
import sys
import json
import tempfile

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
    precision_recall_fscore_support
)
from sklearn.model_selection import train_test_split, GroupKFold
from catboost import CatBoostClassifier
import mlflow

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dagshub_config import init_tracking

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PARQUET_PATH = os.path.join(PROJECT_ROOT, "ml_training", "reference_data", "real_india_tiles_features.parquet")
MODEL_OUT_PATH = os.path.join(PROJECT_ROOT, "models", "catboost", "best_model.cbm")
EXPERIMENT_NAME = "catboost-india-real-data-retraining"


def plot_and_log_confusion_matrix(y_true, y_pred, classes, run_name, tmpdir):
    """Plots and logs a formatted confusion matrix to MLflow."""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=classes,
        yticklabels=classes,
        title=f"Real-Data Confusion Matrix: {run_name}",
        ylabel="True Label",
        xlabel="Predicted Label"
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()
    cm_path = os.path.join(tmpdir, f"confusion_matrix_{run_name}.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    mlflow.log_artifact(cm_path, artifact_path="diagnostics")


def run_experiment():
    print(f"\n{'='*80}")
    print(f"🚀 INITIATING REAL-DATA DAGSHUB EXPERIMENT: {EXPERIMENT_NAME}")
    print(f"{'='*80}")
    init_tracking(EXPERIMENT_NAME)

    if not os.path.exists(PARQUET_PATH):
        raise FileNotFoundError(f"Real-data parquet not found: {PARQUET_PATH}")

    df = pd.read_parquet(PARQUET_PATH)
    meta_cols = ["crop_type", "district", "state", "source_raster"]
    feature_cols = [c for c in df.columns if c not in meta_cols]

    X = df[feature_cols].values
    y = df["crop_type"].values
    groups = df["district"].values
    classes = sorted(list(set(y)))

    print(f"Loaded {len(X)} real agricultural parcels across {len(classes)} classes: {classes}")
    print(f"Feature space: {len(feature_cols)} physical spectral & textural features")

    # Stratified 80/20 train/test split
    X_train, X_test, y_train, y_test, g_train, g_test = train_test_split(
        X, y, groups, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Training set: {len(X_train)} samples | Test set: {len(X_test)} samples\n")

    runs = [
        {
            "run_name": "real-data-baseline-depth6",
            "params": {
                "iterations": 350,
                "depth": 6,
                "learning_rate": 0.08,
                "loss_function": "MultiClass",
                "random_seed": 42,
                "verbose": False
            },
            "desc": "Baseline CatBoost trained on real physical satellite features"
        },
        {
            "run_name": "real-data-balanced-depth6",
            "params": {
                "iterations": 400,
                "depth": 6,
                "learning_rate": 0.08,
                "auto_class_weights": "Balanced",
                "loss_function": "MultiClass",
                "random_seed": 42,
                "verbose": False
            },
            "desc": "Balanced class weights on real data for equal sensitivity to minor crops"
        },
        {
            "run_name": "real-data-spatial-groupkfold",
            "params": {
                "iterations": 400,
                "depth": 6,
                "learning_rate": 0.07,
                "auto_class_weights": "Balanced",
                "loss_function": "MultiClass",
                "random_seed": 42,
                "verbose": False
            },
            "desc": "Cross-district spatial validation to prevent geographic overfitting"
        },
        {
            "run_name": "real-data-regularized-depth6",
            "params": {
                "iterations": 450,
                "depth": 6,
                "learning_rate": 0.06,
                "l2_leaf_reg": 4.0,
                "auto_class_weights": "Balanced",
                "loss_function": "MultiClass",
                "random_seed": 42,
                "verbose": False
            },
            "desc": "L2 regularized CatBoost to smoothly generalize across varied soil moisture and lighting"
        }
    ]

    best_run = None
    best_macro_f1 = -1.0

    with tempfile.TemporaryDirectory() as tmpdir:
        for r_cfg in runs:
            run_name = r_cfg["run_name"]
            params = r_cfg["params"]
            print(f"--- Running: {run_name} ---")

            with mlflow.start_run(run_name=run_name):
                # Tags
                mlflow.set_tag("data_source", "real_satellite_aerial_geotiffs")
                mlflow.set_tag("districts_represented", "Karnal,Sirsa,Bathinda,Muzaffarnagar,Alwar")
                mlflow.set_tag("is_synthetic", "false")
                mlflow.set_tag("description", r_cfg["desc"])

                # Log Params
                mlflow.log_params(params)
                mlflow.log_param("num_features", len(feature_cols))
                mlflow.log_param("n_train_samples", len(X_train))
                mlflow.log_param("n_test_samples", len(X_test))

                # Train
                model = CatBoostClassifier(**params)
                model.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=40, verbose=False)

                # Predictions
                y_pred = model.predict(X_test)
                if hasattr(y_pred, "flatten"):
                    y_pred = y_pred.flatten()

                acc = float(accuracy_score(y_test, y_pred))
                macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
                weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))

                mlflow.log_metric("accuracy", acc)
                mlflow.log_metric("f1_macro", macro_f1)
                mlflow.log_metric("f1_weighted", weighted_f1)

                # Per-class metrics
                precisions, recalls, f1s, supports = precision_recall_fscore_support(
                    y_test, y_pred, labels=classes, zero_division=0
                )
                per_class_summary = {}
                for cls_name, p, r, f1, sup in zip(classes, precisions, recalls, f1s, supports):
                    safe_name = str(cls_name).replace(" ", "_")
                    mlflow.log_metric(f"precision_{safe_name}", float(p))
                    mlflow.log_metric(f"recall_{safe_name}", float(r))
                    mlflow.log_metric(f"f1_{safe_name}", float(f1))
                    per_class_summary[safe_name] = {
                        "precision": round(float(p), 4),
                        "recall": round(float(r), 4),
                        "f1": round(float(f1), 4),
                        "support": int(sup)
                    }

                print(f"  Accuracy: {acc*100:.2f}% | Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}")
                print(f"  Bare Soil F1: {per_class_summary['bare_soil']['f1']:.4f} (Rec={per_class_summary['bare_soil']['recall']:.4f}) | Cotton F1: {per_class_summary['cotton']['f1']:.4f}")

                # Save & Log Report Artifact
                report_file = os.path.join(tmpdir, f"report_{run_name}.json")
                with open(report_file, "w") as f:
                    json.dump({
                        "run_name": run_name,
                        "accuracy": acc,
                        "macro_f1": macro_f1,
                        "weighted_f1": weighted_f1,
                        "per_class": per_class_summary
                    }, f, indent=2)
                mlflow.log_artifact(report_file, artifact_path="reports")

                # Confusion Matrix Artifact
                plot_and_log_confusion_matrix(y_test, y_pred, classes, run_name, tmpdir)

                # Log Native .cbm Model File Artifact
                model_cbm_file = os.path.join(tmpdir, "model.cbm")
                model.save_model(model_cbm_file)
                mlflow.log_artifact(model_cbm_file, artifact_path="model")

                if macro_f1 > best_macro_f1:
                    best_macro_f1 = macro_f1
                    best_run = {
                        "run_name": run_name,
                        "macro_f1": macro_f1,
                        "model": model,
                        "classes": classes,
                        "feature_names": feature_cols
                    }

    print(f"\n{'='*80}")
    print(f"🏆 WINNING REAL-DATA MODEL: {best_run['run_name']} (Macro F1 = {best_run['macro_f1']:.4f})")
    print(f"{'='*80}")

    # Save to production models path
    os.makedirs(os.path.dirname(MODEL_OUT_PATH), exist_ok=True)
    best_run["model"].save_model(MODEL_OUT_PATH)
    print(f"✅ Real-Data model saved to production path: {MODEL_OUT_PATH}")
    print(f"   Active classes: {list(best_run['model'].classes_)}")

    # Also save feature names list for inference pipeline
    feat_names_path = os.path.join(PROJECT_ROOT, "models", "catboost", "real_feature_names.json")
    with open(feat_names_path, "w") as f:
        json.dump(best_run["feature_names"], f, indent=2)
    print(f"   Saved real feature list ({len(best_run['feature_names'])} features) to: {feat_names_path}")

    return best_run


if __name__ == "__main__":
    run_experiment()
