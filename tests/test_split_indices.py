import unittest

import numpy as np
import pandas as pd

from teleconsultations.run_modular_scenarios import _compute_split_indices as modular_split_indices
from teleconsultations.run_shadow_mode_experiment import _compute_split_indices as shadow_split_indices


def _build_df_with_dates() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "registration_datetime": [
                "2024-01-01T00:00:00Z",
                "2024-01-02T00:00:00Z",
                "2024-01-03T00:00:00Z",
                "2024-01-04T00:00:00Z",
                "2024-01-05T00:00:00Z",
            ]
        }
    )


class SplitIndicesTests(unittest.TestCase):
    def setUp(self):
        self.df = _build_df_with_dates()
        self.y_enc = np.array([0, 0, 1, 1, 1])

    def _assert_temporal_split_shapes(self, fn):
        idx_train, idx_test = fn(
            self.df,
            self.y_enc,
            validation_mode="temporal_holdout",
            test_size=0.4,
            time_col="registration_datetime",
        )
        self.assertEqual(len(idx_train), 3)
        self.assertEqual(len(idx_test), 2)
        self.assertTrue(max(idx_train) < min(idx_test))

    def _assert_random_split_shapes(self, fn):
        idx_train, idx_test = fn(
            self.df,
            self.y_enc,
            validation_mode="random_holdout",
            test_size=0.4,
            time_col="registration_datetime",
        )
        self.assertEqual(len(idx_train), 3)
        self.assertEqual(len(idx_test), 2)
        self.assertEqual(len(set(idx_train).intersection(set(idx_test))), 0)

    def _assert_invalid_mode_raises(self, fn):
        with self.assertRaises(ValueError):
            fn(
                self.df,
                self.y_enc,
                validation_mode="invalid_mode",
                test_size=0.4,
                time_col="registration_datetime",
            )

    def _assert_missing_time_col_raises(self, fn):
        with self.assertRaises(ValueError):
            fn(
                self.df,
                self.y_enc,
                validation_mode="temporal_holdout",
                test_size=0.4,
                time_col="missing_col",
            )

    def _assert_not_enough_valid_dates_raises(self, fn):
        df_bad = pd.DataFrame({"registration_datetime": [None, None, "2024-01-01T00:00:00Z"]})
        y_enc_bad = np.array([0, 1, 1])
        with self.assertRaises(ValueError):
            fn(
                df_bad,
                y_enc_bad,
                validation_mode="temporal_holdout",
                test_size=0.4,
                time_col="registration_datetime",
            )

    def test_modular_split_indices_rules(self):
        self._assert_temporal_split_shapes(modular_split_indices)
        self._assert_random_split_shapes(modular_split_indices)
        self._assert_invalid_mode_raises(modular_split_indices)
        self._assert_missing_time_col_raises(modular_split_indices)
        self._assert_not_enough_valid_dates_raises(modular_split_indices)

    def test_shadow_split_indices_rules(self):
        self._assert_temporal_split_shapes(shadow_split_indices)
        self._assert_random_split_shapes(shadow_split_indices)
        self._assert_invalid_mode_raises(shadow_split_indices)
        self._assert_missing_time_col_raises(shadow_split_indices)
        self._assert_not_enough_valid_dates_raises(shadow_split_indices)


if __name__ == "__main__":
    unittest.main()
