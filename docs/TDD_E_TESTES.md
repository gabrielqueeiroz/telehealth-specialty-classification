# Tests

Public-safe unit tests live under `tests/` and use synthetic or mocked rows. They do not load the private dataset and do not recompute holdout metrics.

```bash
python -m unittest discover -s tests -p "test_*.py"
```

Covered areas:

- structured specialty JSON parsing
- dataset builders / leakage guards
- holdout split-index helpers used by the classical runner
- inference helpers still imported by the TF-IDF + Random Forest holdout script
