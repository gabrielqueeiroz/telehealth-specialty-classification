import unittest

from teleconsultations.inference import suggest_labels_with_threshold


class SuggestLabelsWithThresholdTests(unittest.TestCase):
    def test_returns_fallback_when_empty_probs(self):
        result = suggest_labels_with_threshold([], [])
        self.assertEqual(result, ["Sem sugestão"])

    def test_returns_fallback_when_nothing_passes_threshold(self):
        result = suggest_labels_with_threshold(
            probs=[0.1, 0.2, 0.3],
            labels=["A", "B", "C"],
            threshold=0.35,
            fallback_label="Sem sugestao",
        )
        self.assertEqual(result, ["Sem sugestao"])

    def test_returns_fallback_for_low_confidence(self):
        result = suggest_labels_with_threshold(
            probs=[0.2, 0.21, 0.19],
            labels=["A", "B", "C"],
            threshold=0.2,
            low_confidence_threshold=0.25,
            fallback_label="Sem sugestao",
        )
        self.assertEqual(result, ["Sem sugestao"])

    def test_returns_sorted_labels_and_applies_top_k(self):
        result = suggest_labels_with_threshold(
            probs=[0.4, 0.6, 0.5],
            labels=["A", "B", "C"],
            threshold=0.4,
            top_k=2,
        )
        self.assertEqual(result, ["B", "C"])

    def test_raises_for_non_1d_probs(self):
        with self.assertRaises(ValueError):
            suggest_labels_with_threshold(
                probs=[[0.3, 0.7]],
                labels=["A", "B"],
            )

    def test_raises_for_mismatched_lengths(self):
        with self.assertRaises(ValueError):
            suggest_labels_with_threshold(
                probs=[0.3, 0.7],
                labels=["A"],
            )


if __name__ == "__main__":
    unittest.main()
