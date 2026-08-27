import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from teleconsultations.ontologies.ciap2 import load_ciap2_index
from teleconsultations.ontologies.cid10 import load_optional_cid10_index, validate_cid10_code
from teleconsultations.preprocessing.codes import _expand_compact_icd, extract_text_codes
from teleconsultations.run_shadow_mode_experiment import run_cross_validation
from teleconsultations import prepare_real_dataset


class OntologyFailureTests(unittest.TestCase):
    def test_load_ciap2_index_raises_for_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "broken_ciap.json"
            p.write_text("{invalid_json", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                load_ciap2_index(p)

    def test_load_optional_cid10_index_returns_none_when_file_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "missing.json"
            self.assertIsNone(load_optional_cid10_index(p))

    def test_validate_cid10_code_rejects_invalid_values(self):
        self.assertFalse(validate_cid10_code("A1"))
        self.assertFalse(validate_cid10_code("123"))
        self.assertFalse(validate_cid10_code("ABCD"))


class PreprocessingFailureSafetyTests(unittest.TestCase):
    def test_expand_compact_icd_does_not_break_unrelated_text(self):
        text = "SEM CODIGO CID NESSE TRECHO"
        self.assertEqual(_expand_compact_icd(text), text)

    def test_extract_text_codes_handles_empty_text(self):
        ext = extract_text_codes("")
        self.assertEqual(ext.ciap, set())
        self.assertEqual(ext.cid10, set())


class ScriptFailureTests(unittest.TestCase):
    def test_run_cross_validation_raises_for_invalid_mode(self):
        df_mock = pd.DataFrame(
            [
                {
                    "specialty_label": "A",
                    "code_dict": {"ciap_A01": 1},
                    "registration_datetime": "2024-01-01T00:00:00Z",
                },
                {
                    "specialty_label": "B",
                    "code_dict": {"ciap_B02": 1},
                    "registration_datetime": "2024-01-02T00:00:00Z",
                },
            ]
        )
        with patch("teleconsultations.run_shadow_mode_experiment.load_internal", return_value=pd.DataFrame()), patch(
            "teleconsultations.run_shadow_mode_experiment.build_classification_table",
            return_value=df_mock,
        ):
            with self.assertRaises(ValueError):
                run_cross_validation(
                    min_label_count=1,
                    threshold=0.3,
                    low_confidence_threshold=0.2,
                    top_k=2,
                    use_text=False,
                    max_text_features=100,
                    cv_folds=2,
                    validation_mode="invalid_mode",
                    time_col="registration_datetime",
                )

    def test_run_cross_validation_raises_for_missing_time_col_in_walk_forward(self):
        df_mock = pd.DataFrame(
            [
                {"specialty_label": "A", "code_dict": {"ciap_A01": 1}},
                {"specialty_label": "B", "code_dict": {"ciap_B02": 1}},
            ]
        )
        with patch("teleconsultations.run_shadow_mode_experiment.load_internal", return_value=pd.DataFrame()), patch(
            "teleconsultations.run_shadow_mode_experiment.build_classification_table",
            return_value=df_mock,
        ):
            with self.assertRaises(ValueError):
                run_cross_validation(
                    min_label_count=1,
                    threshold=0.3,
                    low_confidence_threshold=0.2,
                    top_k=2,
                    use_text=False,
                    max_text_features=100,
                    cv_folds=2,
                    validation_mode="walk_forward",
                    time_col="registration_datetime",
                )

    def test_prepare_real_dataset_fails_when_code_dict_missing(self):
        df_mock = pd.DataFrame(
            [
                {
                    "teleconsultation_id": 1,
                    "primary_text": "TEXTO",
                    "registration_datetime": "2024-01-01T00:00:00Z",
                    "status_normalized": "completed",
                    "specialty_label": "Cardiologia",
                }
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            args = Namespace(
                min_label_count=1,
                input=None,
                target_mode="single",
                ciap_only=False,
                split_unspecified_neurology=False,
                output=Path(tmpdir) / "out.csv",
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
                with self.assertRaises(KeyError):
                    prepare_real_dataset.main()


if __name__ == "__main__":
    unittest.main()
