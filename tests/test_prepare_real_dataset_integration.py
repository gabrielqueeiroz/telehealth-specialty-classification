import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from teleconsultations import prepare_real_dataset


class PrepareRealDatasetIntegrationTests(unittest.TestCase):
    def test_main_writes_single_mode_csv_with_code_json(self):
        df_mock = pd.DataFrame(
            [
                {
                    "teleconsultation_id": 1,
                    "primary_text": "TEXTO",
                    "registration_datetime": "2024-01-01T00:00:00Z",
                    "status_normalized": "completed",
                    "specialty_label": "Cardiologia",
                    "code_dict": {"CIAP_K74": 1},
                }
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "single_out.csv"
            args = Namespace(
                min_label_count=1,
                input=None,
                target_mode="single",
                ciap_only=False,
                split_unspecified_neurology=False,
                output=out_path,
                leakage_report_output=Path(tmpdir) / "leakage.json",
                strict_leakage_check=False,
            )
            with patch("argparse.ArgumentParser.parse_args", return_value=args), patch(
                "teleconsultations.prepare_real_dataset.load_internal",
                return_value=pd.DataFrame(),
            ), patch(
                "teleconsultations.prepare_real_dataset.build_classification_table",
                return_value=df_mock,
            ):
                prepare_real_dataset.main()

            self.assertTrue(out_path.exists())
            out_df = pd.read_csv(out_path)
            self.assertIn("specialty_label", out_df.columns)
            self.assertIn("code_json", out_df.columns)
            self.assertEqual(out_df.iloc[0]["specialty_label"], "Cardiologia")
            self.assertEqual(json.loads(out_df.iloc[0]["code_json"]), {"CIAP_K74": 1})

    def test_main_writes_multi_mode_csv_with_specialty_labels_json(self):
        df_mock = pd.DataFrame(
            [
                {
                    "teleconsultation_id": 2,
                    "primary_text": "TEXTO 2",
                    "registration_datetime": "2024-01-02T00:00:00Z",
                    "status_normalized": "completed",
                    "specialty_labels": ["Cardiologia", "Neurologia"],
                    "code_dict": {"CIAP_N89": 1},
                }
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "multi_out.csv"
            args = Namespace(
                min_label_count=1,
                input=None,
                target_mode="multi",
                ciap_only=True,
                split_unspecified_neurology=True,
                output=out_path,
                leakage_report_output=Path(tmpdir) / "leakage.json",
                strict_leakage_check=False,
            )
            with patch("argparse.ArgumentParser.parse_args", return_value=args), patch(
                "teleconsultations.prepare_real_dataset.load_internal",
                return_value=pd.DataFrame(),
            ), patch(
                "teleconsultations.prepare_real_dataset.build_classification_table",
                return_value=df_mock,
            ):
                prepare_real_dataset.main()

            self.assertTrue(out_path.exists())
            out_df = pd.read_csv(out_path)
            self.assertIn("specialty_labels_json", out_df.columns)
            self.assertNotIn("specialty_labels", out_df.columns)
            self.assertEqual(
                json.loads(out_df.iloc[0]["specialty_labels_json"]),
                ["Cardiologia", "Neurologia"],
            )
            self.assertEqual(json.loads(out_df.iloc[0]["code_json"]), {"CIAP_N89": 1})


if __name__ == "__main__":
    unittest.main()
