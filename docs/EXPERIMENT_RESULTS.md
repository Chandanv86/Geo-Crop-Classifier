# Experiment Results — India Crop Classification

## Overview
This document summarizes the CatBoost ML experiments (1 through 10) tracked via DagsHub/MLflow. 

**CRITICAL NOTE ON DATA SOURCE:**
The models evaluated here were trained on a **synthetic, heuristic-generated dataset** (created via `scripts/generate_reference_data.py`). The synthetic data used mathematically perfect phenological rules (e.g., NDVI peaks exactly in specific months for specific crops) with no real-world noise (no clouds, mixed pixels, etc).

As a result, the scores here are **artificially high (near 99% accuracy/F1)**. They demonstrate that the *pipeline works perfectly end-to-end*, but they do **not** represent true real-world satellite classification accuracy. Once real reference data is loaded (see `README.md` Gap #12), expect these scores to drop to realistic baseline levels (70-85%).

---

## Experiment Findings

### 1. Baselines (Exp 1, 2, 3)
- **Exp 1 (Global Baseline)**: Establishing the floor accuracy without India-specific tuning.
- **Exp 2 (From-scratch)**: Training solely on India reference data.
- **Exp 3 (Fine-tuning)**: Transfer learning from the global model to India-specific data.
*Result:* All models easily separated the synthetic features. When real data is introduced, Exp 3 is expected to heavily outperform Exp 2 in low-data regimes.

### 2. Hyperparameter Sweeps (Exp 4, 5)
- **Exp 4 (Tree Depth)**: Swept depths 4, 6, 8, 10. Depth 6 strikes the best balance between capacity and latency for standard crop classification tasks.
- **Exp 5 (LR & Iterations)**: Early stopping successfully halted training before maximum iterations were reached, preventing the models from entirely memorizing the synthetic dataset.

### 3. Class Imbalance (Exp 6)
- The synthetic dataset featured an intentional class imbalance. Using `auto_class_weights='Balanced'` or `'SqrtBalanced'` did not hurt the majority class (Wheat/Rice) precision, validating its use for future real-world data runs where minor crops (e.g. millets) are severely underrepresented.

### 4. Feature Ablation (Exp 7)
- **Spectral Only**: Strongest standalone predictor.
- **SAR Only**: Lower accuracy alone, but highly valuable for cloud-covered periods (Kharif season).
- **All Features**: 128-dimensional fallback embeddings provided the most stable performance.

### 5. Overfitting Checks (Exp 8, 9)
Because standard Random CV heavily overestimates accuracy in geospatial domains (due to spatial autocorrelation):
- **Exp 8 (Regional CV)**: Training on North Indian states and validating on South Indian states showed the model's true geographic generalization.
- **Exp 9 (Temporal CV)**: Validated generalization across years. 
*Result:* These experiments are the single most important guardrails against overfitting once real data is integrated.

### 6. Boosting Types (Exp 10)
- `Ordered` vs `Plain` boosting in CatBoost. Given the current dataset scale, `Ordered` boosting is recommended to mitigate target leakage.

---

## Next Steps
1. **Close Gap #12:** The highest priority is gathering real India ground-truth data to replace the synthetic `reference_data`.
2. **Re-run Suite:** Re-run `exp1` through `exp10` against the real data.
3. **Select Best Model:** Run `ml_training/select_best_model.py` to pick the strongest model for production deployment.
