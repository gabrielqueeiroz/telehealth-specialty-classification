import unittest

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.ensemble import RandomForestClassifier

from teleconsultations.run_shadow_mode_experiment import (
    _compute_critical_recall,
    _measure_inference_latency_ms,
    _multiclass_brier_score,
)


class ShadowMetricsMinPackageTests(unittest.TestCase):
    def test_multiclass_brier_score_is_zero_for_perfect_probs(self):
        y_true = np.array([0, 1])
        proba = np.array([[1.0, 0.0], [0.0, 1.0]])
        score = _multiclass_brier_score(y_true, proba, n_classes=2)
        self.assertEqual(score, 0.0)

    def test_compute_critical_recall_uses_only_available_classes(self):
        y_true = np.array([0, 1, 1, 0])
        y_pred = np.array([0, 1, 0, 0])
        class_names = ["Cardiologia", "Neurologia"]
        recall, available = _compute_critical_recall(
            y_true,
            y_pred,
            class_names,
            critical_classes=["Neurologia", "ClasseInexistente"],
        )
        self.assertEqual(available, ["Neurologia"])
        self.assertAlmostEqual(recall, 0.5, places=6)

    def test_compute_critical_recall_returns_none_when_empty(self):
        y_true = np.array([0, 1])
        y_pred = np.array([0, 1])
        recall, available = _compute_critical_recall(y_true, y_pred, ["A", "B"], [])
        self.assertIsNone(recall)
        self.assertEqual(available, [])

    def test_measure_inference_latency_returns_non_negative_values(self):
        x = np.array([[0.0], [1.0], [2.0], [3.0]])
        y = np.array([0, 0, 1, 1])
        clf = RandomForestClassifier(n_estimators=10, random_state=42)
        clf.fit(x, y)

        p50, p95 = _measure_inference_latency_ms(clf, csr_matrix(x), max_samples=4)
        self.assertGreaterEqual(p50, 0.0)
        self.assertGreaterEqual(p95, 0.0)
        self.assertGreaterEqual(p95, p50)


if __name__ == "__main__":
    unittest.main()
