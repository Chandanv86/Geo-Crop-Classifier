"""
Tests for the season crop model in the WorldCereal service (services/worldcereal_service/crop_model.py).

No network and no external data: a synthetic wheat-like field time series is built in memory.
Model tests are skipped when models/crop/tempcnn_<season>.pt is missing (DVC-tracked, see guide Part 10.10).
Run with: pytest tests/services/test_crop_model.py
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "services", "worldcereal_service"))
import crop_model as cm  # noqa: E402

HAS = {s: (cm.MODEL_DIR / f"tempcnn_{s}.pt").exists() for s in ("rabi", "kharif")}


def _field(season="rabi", year=2022, cloudy_every=3):
    """Dekad rows like the openEO CSV: reflectance x1e4 and linear sigma0, with some cloudy (NaN) dekads."""
    start, _ = cm.season_window(season, year)
    # openEO dekad labels: the 1st, 11th and 21st of each month
    dates = [start + pd.DateOffset(months=k // 3, days=10 * (k % 3)) for k in range(27)]
    t = np.arange(27)
    green = np.exp(-((t - 15) / 4.0) ** 2)                      # NDVI-like bump, peak mid-season
    red, nir = 900 - 600 * green, 2200 + 2500 * green
    rows = []
    for k, d in enumerate(dates):
        r = {"date": d, "B02": 600, "B03": 900, "B04": red[k], "B05": 1300, "B06": 2000, "B07": 2300,
             "B08": nir[k], "B8A": nir[k] * 1.03, "B11": 2400 - 600 * green[k], "B12": 1600 - 500 * green[k],
             "VV": 0.05 + 0.04 * green[k], "VH": 0.01 + 0.02 * green[k]}
        if k % cloudy_every == 1:
            for b in cm.S2_BANDS:
                r[b] = np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def test_season_windows_match_training():
    assert cm.season_window("rabi", 2022) == (pd.Timestamp("2021-09-01"), pd.Timestamp("2022-06-01"))
    assert cm.season_window("kharif", 2022) == (pd.Timestamp("2022-04-01"), pd.Timestamp("2023-01-01"))


def test_seasons_to_run():
    today = pd.Timestamp("2026-12-13")
    assert cm.seasons_to_run(2024, "auto", today) == ["kharif"]          # both done -> latest
    assert cm.seasons_to_run(2026, "auto", today) == ["rabi"]            # kharif 2026 not finished
    assert cm.seasons_to_run(2024, "both", today) == ["rabi", "kharif"]
    assert cm.seasons_to_run(2026, "kharif", today) == ["kharif"]


def test_weather_dekads_formulas():
    start, _ = cm.season_window("kharif", 2022)
    days = pd.date_range(start, periods=20, freq="D")
    daily = pd.DataFrame({"date": days, "tmax": 40.0, "tmin": 20.0, "precip_mm": 2.0})
    w = cm.weather_dekads(daily, "kharif", 2022)
    # first dekad: 10 days x (30 - 10) GDD, 10 x 2 mm rain, 10 hot days (Tmax > 35)
    assert w[0].tolist() == [200.0, 20.0, 10.0]
    assert np.isnan(w[5]).all()


def test_build_input_shape_and_gap_fill():
    x, diag = cm.build_input(_field(), "rabi", 2022, np.zeros((27, 3), np.float32))
    assert x.shape == (27, 24)
    assert np.isfinite(x).all()
    assert diag["cloud_free_s2_dekads"] == 18                          # 9 of 27 dekads were cloudy
    assert set(np.unique(x[:, -1])) == {0.0, 1.0}                      # OBS flag
    assert int(np.argmax(diag["ndvi"])) == 15


def test_too_cloudy_is_rejected():
    with pytest.raises(ValueError):
        cm.build_input(_field(cloudy_every=1).assign(B04=np.nan), "rabi", 2022, np.zeros((27, 3)))


def test_group_probabilities_sums_lookalikes():
    p = np.array([[0.2, 0.3, 0.5]])
    out, names = cm.group_probabilities(p, ["gram", "lentil", "wheat"], "rabi")
    assert names == ["pulses", "wheat"] and np.allclose(out, [[0.5, 0.5]])


@pytest.mark.skipif(not HAS["rabi"], reason="models/crop/tempcnn_rabi.pt missing")
def test_rabi_model_end_to_end_offline():
    res = cm.classify({"type": "Point", "coordinates": [77.0, 29.0]}, "rabi", 2022,
                      dekads=_field(), daily_weather=pd.DataFrame(columns=["date", "tmax", "tmin", "precip_mm"]))
    probs = res["probabilities"]
    assert abs(sum(probs.values()) - 1) < 0.01
    assert "pulses" in probs and "gram" not in probs
    assert len(res["top3"]) == 3 and res["class"] == res["top3"][0]["crop"]
    assert isinstance(res["flagged_uncertain"], bool)
