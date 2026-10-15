"""
Generate a synthetic reference dataset for training CatBoost experiments.

# FALLBACK: synthetic heuristic-labeled data — NOT real ground truth.
# Every row is tagged source="synthetic_heuristic_labeled".
# These results are directionally meaningful (phenological patterns are
# based on real India crop calendars) but NOT validated real-world accuracy.

This script generates pixel-level features across multiple Indian states,
crop types, and survey years to enable the full experiment suite (exp1-exp10)
to run end-to-end.

Crop calendar references:
  - Wheat (Rabi): sown Oct-Nov, harvested Mar-Apr — Punjab, Haryana, UP, Rajasthan
  - Rice (Kharif): transplanted Jun-Jul, harvested Oct-Nov — all states
  - Mustard (Rabi): sown Oct, harvested Feb-Mar — Rajasthan, Haryana, UP
  - Cotton (Kharif): sown May-Jun, harvested Oct-Dec — Gujarat (proxy: Rajasthan), AP
  - Sugarcane: perennial, planted Feb-Mar — UP, Karnataka
"""
import os
import sys
import numpy as np
import pandas as pd

# Add the worldcereal_service to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "services", "worldcereal_service"))
from preprocessing import generate_synthetic_pixel_timeseries
from presto_inference import extract_embeddings, EMBEDDING_DIM

# Configuration
TOTAL_SAMPLES = 1500  # Across all states/crops
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "ml_training", "reference_data", "presto_embeddings_train.parquet")

# State → crops distribution (reflects real Indian agricultural geography)
STATE_CROP_CONFIG = {
    "Punjab": {
        "crops": {"wheat": 40, "rice": 35, "cotton": 10, "mustard": 5, "sugarcane": 5},
        "lat_range": (30.0, 32.0), "lon_range": (74.5, 76.5),
    },
    "Haryana": {
        "crops": {"wheat": 35, "rice": 30, "mustard": 15, "cotton": 10, "sugarcane": 10},
        "lat_range": (28.5, 30.5), "lon_range": (75.5, 77.5),
    },
    "Uttar Pradesh": {
        "crops": {"wheat": 30, "rice": 25, "sugarcane": 25, "mustard": 10, "cotton": 5},
        "lat_range": (26.0, 28.5), "lon_range": (79.0, 83.0),
    },
    "Rajasthan": {
        "crops": {"wheat": 25, "mustard": 30, "cotton": 20, "rice": 5, "sugarcane": 5},
        "lat_range": (24.5, 27.5), "lon_range": (71.0, 76.0),
    },
    "Karnataka": {
        "crops": {"rice": 30, "sugarcane": 25, "cotton": 20, "wheat": 5, "mustard": 5},
        "lat_range": (12.0, 15.5), "lon_range": (75.0, 77.5),
    },
    "Tamil Nadu": {
        "crops": {"rice": 45, "sugarcane": 20, "cotton": 15, "wheat": 0, "mustard": 0},
        "lat_range": (9.5, 13.0), "lon_range": (77.0, 80.0),
    },
    "Andhra Pradesh": {
        "crops": {"rice": 35, "cotton": 25, "sugarcane": 15, "wheat": 0, "mustard": 5},
        "lat_range": (14.0, 17.0), "lon_range": (78.0, 81.0),
    },
    "Telangana": {
        "crops": {"rice": 30, "cotton": 30, "sugarcane": 15, "wheat": 0, "mustard": 5},
        "lat_range": (16.5, 19.5), "lon_range": (77.5, 80.5),
    },
}

SURVEY_YEARS = [2022, 2023, 2024]


def generate_dataset():
    """Generate the full synthetic dataset."""
    rng = np.random.RandomState(42)
    all_rows = []

    # Calculate per-state sample count (roughly equal, adjusted by config)
    samples_per_state = TOTAL_SAMPLES // len(STATE_CROP_CONFIG)

    sample_id = 0
    for state, config in STATE_CROP_CONFIG.items():
        crops = config["crops"]
        total_weight = sum(crops.values())
        if total_weight == 0:
            continue

        lat_min, lat_max = config["lat_range"]
        lon_min, lon_max = config["lon_range"]

        for crop_type, weight in crops.items():
            if weight == 0:
                continue

            n_samples = max(5, int(samples_per_state * weight / total_weight))

            # Generate synthetic pixel time series for this crop
            ts = generate_synthetic_pixel_timeseries(
                n_pixels=n_samples,
                crop_type=crop_type,
                random_state=sample_id,
            )

            # Extract handcrafted features
            embeddings = extract_embeddings(ts)

            # Generate random coordinates within state bounds
            lats = rng.uniform(lat_min, lat_max, n_samples)
            lons = rng.uniform(lon_min, lon_max, n_samples)

            # Assign survey years (distribute across years)
            years = rng.choice(SURVEY_YEARS, n_samples)

            for i in range(n_samples):
                row = {
                    "sample_id": sample_id,
                    "crop_type": crop_type,
                    "state": state,
                    "lat": lats[i],
                    "lon": lons[i],
                    "survey_year": int(years[i]),
                    "source": "synthetic_heuristic_labeled",
                }
                # Add embedding columns
                for dim in range(EMBEDDING_DIM):
                    row[f"emb_{dim}"] = float(embeddings[i, dim])

                all_rows.append(row)
                sample_id += 1

    df = pd.DataFrame(all_rows)

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Print summary
    print(f"\n{'='*60}")
    print(f"SYNTHETIC REFERENCE DATASET GENERATED")
    print(f"{'='*60}")
    print(f"Total samples: {len(df)}")
    print(f"States: {df['state'].nunique()} — {sorted(df['state'].unique())}")
    print(f"Crop types: {df['crop_type'].nunique()} — {sorted(df['crop_type'].unique())}")
    print(f"Survey years: {sorted(df['survey_year'].unique())}")
    print(f"Embedding dimensions: {EMBEDDING_DIM}")
    print(f"Source: {df['source'].unique()}")
    print(f"\nPer-state breakdown:")
    print(df.groupby("state")["crop_type"].value_counts().unstack(fill_value=0))
    print(f"\nPer-year breakdown:")
    print(df["survey_year"].value_counts().sort_index())
    print(f"\n# FALLBACK: This is synthetic heuristic-labeled data,")
    print(f"# NOT real ground truth. See script docstring for details.")
    print(f"{'='*60}\n")

    return df


if __name__ == "__main__":
    df = generate_dataset()

    # Ensure output directory exists
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    # Save
    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"Saved to: {OUTPUT_PATH}")
    print(f"File size: {os.path.getsize(OUTPUT_PATH) / 1024:.1f} KB")
