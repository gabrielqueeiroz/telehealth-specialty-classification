import unittest

import pandas as pd

from teleconsultations.leakage_guard import inspect_leakage


class LeakageGuardTests(unittest.TestCase):
    def test_ok_when_time_and_no_forbidden_features(self):
        df = pd.DataFrame(
            {
                "registration_datetime": ["2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"],
                "primary_text": ["A", "B"],
                "ciap_k74": [1, 0],
            }
        )
        report = inspect_leakage(
            df,
            used_feature_columns=["primary_text", "ciap_k74"],
            time_col="registration_datetime",
        )
        self.assertTrue(report.ok)

    def test_flags_forbidden_feature_name(self):
        df = pd.DataFrame(
            {
                "registration_datetime": ["2026-01-01T00:00:00Z"],
                "outcome_final": [1],
            }
        )
        report = inspect_leakage(
            df,
            used_feature_columns=["outcome_final"],
            time_col="registration_datetime",
        )
        self.assertFalse(report.ok)
        self.assertIn("outcome_final", report.suspicious_columns)

    def test_flags_missing_time_column(self):
        df = pd.DataFrame({"primary_text": ["A"]})
        report = inspect_leakage(df, used_feature_columns=["primary_text"], time_col="registration_datetime")
        self.assertFalse(report.ok)
        self.assertTrue(report.missing_time_col)


if __name__ == "__main__":
    unittest.main()
