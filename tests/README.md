# Tests

```bash
pytest tests/ -v
```

| File | What it checks | Needs |
|---|---|---|
| `tests/services/test_crop_model.py` | crop service: season windows, dekad weather, model input built with the training functions, pulses/millets grouping, auto season | nothing external (satellite fetch is mocked) |
| `tests/services/test_presto_embeddings.py` | Presto wrapper used by the model comparison: input normalisation, masking, embedding shape and determinism | torch + `models/presto/presto_default.pt` (Presto tests skip otherwise) |
| `tests/services/test_polygon_postprocess.py` | field polygon clean-up after segmentation | nothing external |
| `tests/services/test_boundary_service.py` | boundary lookups | boundary GeoJSON data |

Not covered automatically: live openEO/CDSE requests and SAM 2.1 inference (they need credentials,
the checkpoint and a GPU for reasonable speed).
