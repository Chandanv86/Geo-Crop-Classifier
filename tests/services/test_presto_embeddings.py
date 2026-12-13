"""
Tests for the Presto encoder wrapper (services/worldcereal_service/presto_inference.py), used by
scripts/training/presto_embed.py to compare the WorldCereal recipe (Presto embeddings -> CatBoost)
against the engineered features and the TempCNN.

Run with: pytest tests/services/test_presto_embeddings.py
Presto tests are skipped if torch or the checkpoint is missing (scripts/download_presto_weights.py).
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "services", "worldcereal_service"))

import presto_inference as pi  # noqa: E402

needs_presto = pytest.mark.skipif(pi._load_presto_encoder() is None, reason="Presto unavailable")

PEAK_MONTH = {"rice": 8.5, "wheat": 1.5}   # test fixture only: Sep-Oct vs Feb-Mar green peak


def _ts(n=6, crop="rice", seed=0):
    """Test fixture: (n, 12 months, 10 S2 bands + VV/VH dB) with one green peak per crop."""
    rng = np.random.default_rng(seed)
    m = np.arange(12)
    green = np.exp(-0.5 * ((m - PEAK_MONTH[crop]) / 1.5) ** 2)            # 0..1
    ts = np.empty((n, 12, 12), np.float32)
    base = np.array([0.06, 0.08, 0.10, 0.13, 0.18, 0.20, 0.22, 0.23, 0.25, 0.20])
    veg = np.array([-0.02, 0.0, -0.06, 0.02, 0.12, 0.18, 0.25, 0.25, -0.05, -0.08])
    for i in range(n):
        ts[i, :, :10] = base + np.outer(green, veg) + rng.normal(0, 0.005, (12, 10))
        ts[i, :, 10] = -13 + 4 * green + rng.normal(0, 0.3, 12)
        ts[i, :, 11] = -20 + 5 * green + rng.normal(0, 0.3, 12)
    return ts


# ---------------------------------------------------------------- input conversion
def test_to_presto_input_normalisation_and_mask():
    ts = _ts(2)
    ts[0, 3, :10] = np.nan        # cloudy month for pixel 0
    ts[1, 5, 10:] = np.nan        # missing S1 month for pixel 1
    ts[1, 0, 10] = -25.0          # -25 dB -> 0 after Presto normalisation
    x, mask = pi.to_presto_input(ts)
    assert x.shape == mask.shape == (2, 12, 17)
    assert np.isfinite(x).all()
    assert mask[0, 3, 2:12].all() and mask[0, 3, 16] == 1   # S2 + NDVI masked together
    assert mask[0, 3, :2].sum() == 0                          # S1 still present
    assert mask[1, 5, :2].all()
    assert x[1, 0, 0] == pytest.approx(0.0)
    assert mask[:, :, 12:16].all()                            # no ERA5/SRTM given -> masked
    np.testing.assert_allclose(x[0, 0, 2:12], ts[0, 0, :10], rtol=1e-6)  # reflectance passes through


def test_masked_token_counts_follow_group_rules():
    ts = _ts(2)
    ts[0, 3, :10] = np.nan
    _, mask = pi.to_presto_input(ts)
    counts = pi._masked_token_counts(mask)
    # ERA5 (12 tokens) + SRTM (1 static token) masked for both pixels
    assert counts[1] == 12 + 1
    # pixel 0 additionally loses one month of the 6 optical groups (RGB, RE, NIR10, NIR20, SWIR, NDVI)
    assert counts[0] == 13 + 6


# ---------------------------------------------------------------- real Presto
@needs_presto
def test_presto_embeddings_shape_determinism_and_mixed_masks():
    ts = _ts(8, "wheat", seed=1)
    ts[:3, 6:9, :10] = np.nan     # different cloud patterns -> different token counts
    ts[3, :, :10] = np.nan        # a pixel with radar only
    latlons = np.tile([29.69, 76.99], (8, 1))
    e1 = pi.extract_embeddings(ts, latlons=latlons, backend="presto")
    e2 = pi.extract_embeddings(ts, latlons=latlons, backend="presto")
    assert pi.EMBEDDING_SOURCE == "presto"
    assert e1.shape == (8, 128) and np.isfinite(e1).all()
    np.testing.assert_array_equal(e1, e2)


@needs_presto
def test_presto_separates_crop_calendars():
    """Pretrained Presto should place rice pixels closer to other rice pixels
    than to wheat pixels (different seasons), without any fine-tuning."""
    ll = np.array([29.69, 76.99])
    rice = pi.extract_embeddings(_ts(20, "rice", 1), latlons=ll, backend="presto")
    wheat = pi.extract_embeddings(_ts(20, "wheat", 2), latlons=ll, backend="presto")
    def mean_dist(a, b):
        return np.linalg.norm(a[:, None] - b[None], axis=2).mean()
    assert mean_dist(rice, wheat) > max(mean_dist(rice, rice), mean_dist(wheat, wheat))


@needs_presto
def test_presto_requires_latlons():
    with pytest.raises(ValueError):
        pi.extract_embeddings(_ts(2), backend="presto")


def test_handcrafted_backend_still_available():
    e = pi.extract_embeddings(_ts(3), backend="handcrafted")
    assert pi.EMBEDDING_SOURCE == "handcrafted_fallback"
    assert e.shape == (3, 128) and not e[:, 118:].any()
