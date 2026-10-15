# Tests — what actually runs today vs what's blocked

```bash
pip install pytest numpy geopandas shapely scikit-learn
pytest tests/ -v
```

- `tests/services/test_aggregation.py` — ✅ fully runnable, no external deps
- `tests/services/test_polygon_postprocess.py` — ✅ fully runnable, no external deps
- `tests/ml/test_experiment_common.py` — ✅ fully runnable, synthetic data

Everything else in this project (SAM2, FTW, Presto, CatBoost-on-real-data,
openEO fetches) needs real checkpoints/credentials/data per README.md
"Gaps" and is NOT covered by automated tests in this scaffold — that's
genuine follow-up work, not an oversight to hide.
