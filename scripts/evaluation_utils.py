"""Generic evaluation helpers used by the retained specialty-classification experiments.

Extracted from an earlier experiment runner without changing formulas.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.sparse import issparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score


def multiclass_brier_score(y_true_enc: np.ndarray, proba_full: np.ndarray, n_classes: int) -> float:
    y_true_oh = np.eye(n_classes, dtype=float)[y_true_enc]
    return float(np.mean(np.sum((proba_full - y_true_oh) ** 2, axis=1)))


def compute_critical_recall(
    y_true: np.ndarray,
    pred: np.ndarray,
    class_names: list[str],
    critical_classes: list[str],
) -> tuple[float | None, list[str]]:
    if not critical_classes:
        return None, []
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    available = [c for c in critical_classes if c in class_to_idx]
    if not available:
        return None, []
    labels_idx = [class_to_idx[c] for c in available]
    rec = recall_score(y_true, pred, labels=labels_idx, average="macro", zero_division=0)
    return float(rec), available


def measure_inference_latency_ms(
    model: RandomForestClassifier,
    x_test: np.ndarray | object,
    *,
    max_samples: int = 200,
) -> tuple[float, float]:
    n = x_test.shape[0]
    if n == 0:
        return 0.0, 0.0
    sample_n = min(n, max_samples)
    idxs = np.linspace(0, n - 1, sample_n, dtype=int)
    latencies: list[float] = []
    for i in idxs:
        x_row = x_test[i]
        if issparse(x_test):
            x_row = x_row.tocsr()
        else:
            x_row = np.asarray(x_row).reshape(1, -1)
        t0 = time.perf_counter()
        model.predict_proba(x_row)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)
    arr = np.asarray(latencies, dtype=float)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))
