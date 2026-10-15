"""
Model Selection — Phase 5

Queries the MLflow tracking server for all runs in the
catboost-india-crop-classification experiment, selects the best model by
f1_macro (primary, with f1_weighted as tie-break), downloads it, and saves
to models/catboost/best_model.cbm.

Hard filter: excludes any run tagged label_source=random_placeholder.
"""
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import tempfile

import mlflow
from mlflow.tracking import MlflowClient
from catboost import CatBoostClassifier

# Add parent to path for dagshub_config
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from dagshub_config import init_tracking


def select_best_model(output_path: str = None, experiment_name: str = "catboost-india-soil-aware-retraining"):
    """Query MLflow, rank runs, select and save best model."""

    if output_path is None:
        output_path = os.path.join(
            os.path.dirname(__file__), "..", "models", "catboost", "best_model.cbm"
        )

    init_tracking(experiment_name)
    client = MlflowClient()

    # Get experiment (try specified, then fallback if needed)
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        alt_name = "catboost-india-crop-classification"
        print(f"Notice: Experiment '{experiment_name}' not found, trying '{alt_name}'...")
        experiment = client.get_experiment_by_name(alt_name)
        if experiment is None:
            print(f"ERROR: Neither '{experiment_name}' nor '{alt_name}' found.")
            return None

    # Get all runs
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.f1_macro DESC"],
        max_results=100,
    )

    if not runs:
        print("ERROR: No runs found in the experiment.")
        return None

    # Build comparison table
    print(f"\n{'='*100}")
    print(f"MODEL SELECTION REPORT — catboost-india-crop-classification")
    print(f"{'='*100}")
    print(f"\n{'Rank':<5} {'Run Name':<45} {'f1_macro':<10} {'f1_weighted':<12} "
          f"{'accuracy':<10} {'Label Source':<25} {'Has Model'}")
    print("-" * 120)

    ranked_runs = []
    for run in runs:
        metrics = run.data.metrics
        tags = run.data.tags
        label_source = tags.get("label_source", "unknown")

        f1_macro = metrics.get("f1_macro", 0.0)
        f1_weighted = metrics.get("f1_weighted", 0.0)
        accuracy = metrics.get("accuracy", 0.0)

        # Check if model artifact exists
        has_model = False
        try:
            artifacts = client.list_artifacts(run.info.run_id)
            root_paths = [a.path for a in artifacts]
            if "model" in root_paths:
                model_children = client.list_artifacts(run.info.run_id, path="model")
                has_model = len(model_children) > 0 or any(a.path.endswith(".cbm") for a in model_children)
            elif any(p.endswith(".cbm") for p in root_paths):
                has_model = True
        except Exception:
            pass

        ranked_runs.append({
            "run_id": run.info.run_id,
            "run_name": run.info.run_name or "unnamed",
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
            "accuracy": accuracy,
            "label_source": label_source,
            "has_model": has_model,
        })

    # Sort by f1_macro (desc), then f1_weighted (desc) as tie-break
    ranked_runs.sort(key=lambda r: (r["f1_macro"], r["f1_weighted"]), reverse=True)

    for rank, r in enumerate(ranked_runs, 1):
        excluded = " [EXCLUDED: random_placeholder]" if r["label_source"] == "random_placeholder" else ""
        has_mod_str = 'Yes' if r['has_model'] else 'No'
        print(f"{rank:<5} {r['run_name']:<45} {r['f1_macro']:<10.4f} {r['f1_weighted']:<12.4f} "
              f"{r['accuracy']:<10.4f} {r['label_source']:<25} {has_mod_str}{excluded}")

    # Select best: filter out random_placeholder
    eligible = [r for r in ranked_runs if r["label_source"] != "random_placeholder"]

    if not eligible:
        print("\nERROR: No eligible runs (all excluded as random_placeholder)")
        return None

    # Prefer runs with logged model artifacts
    with_model = [r for r in eligible if r["has_model"]]
    best = with_model[0] if with_model else eligible[0]

    print(f"\n{'='*100}")
    print(f"SELECTED BEST MODEL:")
    print(f"  Run Name:    {best['run_name']}")
    print(f"  Run ID:      {best['run_id']}")
    print(f"  f1_macro:    {best['f1_macro']:.4f}")
    print(f"  f1_weighted: {best['f1_weighted']:.4f}")
    print(f"  accuracy:    {best['accuracy']:.4f}")
    print(f"  Label Source: {best['label_source']}")
    print(f"  Has Model:   {best['has_model']}")

    # Download or reconstruct the model
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if best["has_model"]:
        print(f"\nDownloading model artifact from MLflow...")
        try:
            local_path = client.download_artifacts(best["run_id"], "model")
            for root, _, files in os.walk(local_path):
                for f in files:
                    if f.endswith(".cbm"):
                        import shutil
                        shutil.copy2(os.path.join(root, f), output_path)
                        print(f"  Saved .cbm artifact to: {output_path}")
                        break
        except Exception as e:
            print(f"  WARNING: Could not download model artifact: {e}")
            try:
                model_uri = f"runs:/{best['run_id']}/model"
                loaded_model = mlflow.catboost.load_model(model_uri)
                loaded_model.save_model(output_path)
                print(f"  Saved from mlflow.catboost flavor to: {output_path}")
            except Exception as e2:
                print(f"  Fallback flavor load failed: {e2}")

    if not os.path.exists(output_path) or not best["has_model"]:
        print(f"\nWARNING: Selected run has no downloadable model artifact or reconstruction required.")
        print(f"Re-training with the same parameters to create the model file...")

        # Re-train with the best run's params
        run_data = client.get_run(best["run_id"]).data
        params = run_data.params
        tags = run_data.tags
        retrain_params = {}
        for k, v in params.items():
            if k in ["iterations", "depth", "early_stopping_rounds"]:
                retrain_params[k] = int(v)
            elif k in ["learning_rate", "l2_leaf_reg"]:
                retrain_params[k] = float(v)
            elif k in ["loss_function", "eval_metric", "boosting_type", "auto_class_weights"]:
                retrain_params[k] = v

        if "verbose" not in retrain_params:
            retrain_params["verbose"] = False

        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "experiments"))
        is_soil_aware = tags.get("has_bare_soil") == "true" or "soil" in best["run_name"].lower()

        if is_soil_aware:
            from exp11_soil_aware_retraining import prepare_soil_aware_dataset
            from sklearn.model_selection import train_test_split
            X, y, _, _ = prepare_soil_aware_dataset()
            X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        else:
            from _common import load_reference_dataset, train_val_test_split
            X, y, _, _ = load_reference_dataset()
            X_train, X_val, _, y_train, y_val, _ = train_val_test_split(X, y)

        model = CatBoostClassifier(**retrain_params)
        model.fit(X_train, y_train, eval_set=(X_val, y_val))
        model.save_model(output_path)
        print(f"  Re-trained and saved to: {output_path}")

    # Verify the saved model loads
    try:
        verify_model = CatBoostClassifier()
        verify_model.load_model(output_path)
        print(f"\n  Verification: model loads successfully ✓")
        print(f"  Classes: {list(verify_model.classes_)}")
        feat_cnt = getattr(verify_model, "n_features_in_", None)
        if feat_cnt is None:
            feat_cnt = len(getattr(verify_model, "feature_names_", []))
        print(f"  Feature count: {feat_cnt}")
    except Exception as e:
        print(f"\n  Verification FAILED: {e}")

    print(f"\n{'='*100}")
    return best


if __name__ == "__main__":
    exp_name = sys.argv[1] if len(sys.argv) > 1 else "catboost-india-soil-aware-retraining"
    result = select_best_model(experiment_name=exp_name)
    if result:
        print(f"\nDone. Best model saved from experiment '{exp_name}'.")
