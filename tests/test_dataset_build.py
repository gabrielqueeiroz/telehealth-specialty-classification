import unittest
from unittest.mock import patch

import pandas as pd

from teleconsultations.dataset import build_classification_table


def _base_rows() -> list[dict]:
    return [
        {
            "teleconsultation_id": 1,
            "status_normalized": "completed",
            "medicalspecialty_first": "Cardiologia Geral",
            "medicalspecialty": "['Cardiologia Geral']",
            "doubts": "Dor toracica aos esforcos",
            "casedescription": "",
            "clinicalexam": "",
            "diagnostichypothesis": "",
            "medicalprescription": "",
        },
        {
            "teleconsultation_id": 2,
            "status_normalized": "completed",
            "medicalspecialty_first": "Neurologia",
            "medicalspecialty": "['Neurologia']",
            "doubts": "Crianca com cefaleia recorrente",
            "casedescription": "",
            "clinicalexam": "",
            "diagnostichypothesis": "",
            "medicalprescription": "",
        },
        {
            "teleconsultation_id": 3,
            "status_normalized": "completed",
            "medicalspecialty_first": "Neurologia",
            "medicalspecialty": "['Neurologia', 'Cardiologia']",
            "doubts": "Adulto com tontura",
            "casedescription": "",
            "clinicalexam": "",
            "diagnostichypothesis": "",
            "medicalprescription": "",
        },
        {
            "teleconsultation_id": 4,
            "status_normalized": "pending",
            "medicalspecialty_first": "Dermatologia",
            "medicalspecialty": "['Dermatologia']",
            "doubts": "Lesao de pele",
            "casedescription": "",
            "clinicalexam": "",
            "diagnostichypothesis": "",
            "medicalprescription": "",
        },
    ]


class BuildClassificationTableTests(unittest.TestCase):
    def test_single_mode_normalizes_specialty_labels(self):
        df = pd.DataFrame(_base_rows())
        out = build_classification_table(
            df=df,
            target_mode="single",
            status="completed",
            with_code_dict=False,
            normalize_specialties=True,
        )
        self.assertIn("specialty_label", out.columns)
        self.assertIn("Cardiologia", out["specialty_label"].tolist())
        self.assertNotIn("Cardiologia Geral", out["specialty_label"].tolist())

    def test_normalizes_reumatologia_adulto_capitalization(self):
        df = pd.DataFrame(
            [
                {
                    "teleconsultation_id": 99,
                    "status_normalized": "completed",
                    "medicalspecialty_first": "Reumatologia adulto",
                    "medicalspecialty": "['Reumatologia adulto']",
                    "doubts": "Poliartralgia",
                    "casedescription": "",
                    "clinicalexam": "",
                    "diagnostichypothesis": "",
                    "medicalprescription": "",
                }
            ]
        )
        out = build_classification_table(
            df=df,
            target_mode="single",
            status="completed",
            with_code_dict=False,
            normalize_specialties=True,
        )
        self.assertEqual(out.iloc[0]["specialty_label"], "Reumatologia Adulto")

    def test_split_unspecified_neurology_uses_text_heuristic(self):
        df = pd.DataFrame(_base_rows())
        out = build_classification_table(
            df=df,
            target_mode="single",
            status="completed",
            with_code_dict=False,
            normalize_specialties=True,
            split_unspecified_neurology=True,
        )
        labels = out["specialty_label"].tolist()
        self.assertIn("Neurologia Pediátrica", labels)
        self.assertIn("Neurologia Adulto", labels)

    def test_min_label_count_filters_rare_classes_single(self):
        df = pd.DataFrame(_base_rows())
        out = build_classification_table(
            df=df,
            target_mode="single",
            status="completed",
            with_code_dict=False,
            normalize_specialties=False,
            min_label_count=2,
        )
        self.assertTrue((out["specialty_label"] == "Neurologia").all())
        self.assertEqual(len(out), 2)

    def test_multi_mode_parses_lists_and_filters_by_frequency(self):
        df = pd.DataFrame(_base_rows())
        out = build_classification_table(
            df=df,
            target_mode="multi",
            status="completed",
            with_code_dict=False,
            min_label_count=2,
            normalize_specialties=True,
        )
        self.assertIn("specialty_labels", out.columns)
        all_labels = [lbl for row in out["specialty_labels"] for lbl in row]
        self.assertIn("Cardiologia", all_labels)
        self.assertIn("Neurologia", all_labels)
        self.assertNotIn("Cardiologia Geral", all_labels)

    def test_status_completed_filters_rows(self):
        df = pd.DataFrame(_base_rows())
        out = build_classification_table(
            df=df,
            target_mode="single",
            status="completed",
            with_code_dict=False,
        )
        self.assertEqual(set(out["teleconsultation_id"].tolist()), {1, 2, 3})

    def test_requires_text_columns(self):
        df = pd.DataFrame(
            [
                {
                    "teleconsultation_id": 1,
                    "status_normalized": "completed",
                    "medicalspecialty_first": "Cardiologia",
                }
            ]
        )
        with self.assertRaises(ValueError):
            build_classification_table(df=df, with_code_dict=False)

    def test_builds_code_dict_when_enabled(self):
        df = pd.DataFrame(_base_rows()[:1])
        with patch("teleconsultations.dataset.load_optional_cid10_index") as load_index_mock, patch(
            "teleconsultations.dataset._extract_code_dict",
            return_value={"CIAP_K74": 1},
        ) as extract_mock:
            out = build_classification_table(
                df=df,
                target_mode="single",
                status="completed",
                with_code_dict=True,
                include_cid10=False,
            )
        load_index_mock.assert_called_once()
        extract_mock.assert_called_once()
        self.assertIn("code_dict", out.columns)
        self.assertEqual(out.iloc[0]["code_dict"], {"CIAP_K74": 1})

    def test_status_any_keeps_non_completed_rows(self):
        df = pd.DataFrame(_base_rows())
        out = build_classification_table(
            df=df,
            target_mode="single",
            status="any",
            with_code_dict=False,
        )
        self.assertEqual(set(out["teleconsultation_id"].tolist()), {1, 2, 3, 4})

    def test_multi_mode_fallback_parse_for_malformed_specialty_string(self):
        df = pd.DataFrame(
            [
                {
                    "teleconsultation_id": 10,
                    "status_normalized": "completed",
                    "medicalspecialty_first": "Cardiologia",
                    "medicalspecialty": "Cardiologia;Neurologia",
                    "doubts": "Queixa mista",
                    "casedescription": "",
                    "clinicalexam": "",
                    "diagnostichypothesis": "",
                    "medicalprescription": "",
                }
            ]
        )
        out = build_classification_table(
            df=df,
            target_mode="multi",
            status="completed",
            with_code_dict=False,
        )
        self.assertEqual(out.iloc[0]["specialty_labels"], ["Cardiologia", "Neurologia"])

    def test_raises_when_single_label_column_missing(self):
        df = pd.DataFrame(
            [
                {
                    "teleconsultation_id": 1,
                    "status_normalized": "completed",
                    "doubts": "dor",
                }
            ]
        )
        with self.assertRaises(ValueError):
            build_classification_table(
                df=df,
                target_mode="single",
                label_col="medicalspecialty_first",
                with_code_dict=False,
            )

    def test_raises_when_multi_column_missing(self):
        df = pd.DataFrame(
            [
                {
                    "teleconsultation_id": 1,
                    "status_normalized": "completed",
                    "medicalspecialty_first": "Cardiologia",
                    "doubts": "dor",
                }
            ]
        )
        with self.assertRaises(ValueError):
            build_classification_table(
                df=df,
                target_mode="multi",
                with_code_dict=False,
            )

    def test_custom_text_cols_are_used_to_build_primary_text(self):
        df = pd.DataFrame(
            [
                {
                    "teleconsultation_id": 20,
                    "status_normalized": "completed",
                    "medicalspecialty_first": "Cardiologia",
                    "custom_notes": "texto customizado",
                }
            ]
        )
        out = build_classification_table(
            df=df,
            target_mode="single",
            with_code_dict=False,
            text_cols=["custom_notes"],
        )
        self.assertIn("primary_text", out.columns)
        self.assertEqual(out.iloc[0]["primary_text"], "TEXTO CUSTOMIZADO")

    def test_min_label_count_filters_multi_and_drops_empty_rows(self):
        df = pd.DataFrame(
            [
                {
                    "teleconsultation_id": 1,
                    "status_normalized": "completed",
                    "medicalspecialty_first": "A",
                    "medicalspecialty": "['A', 'B']",
                    "doubts": "x",
                    "casedescription": "",
                    "clinicalexam": "",
                    "diagnostichypothesis": "",
                    "medicalprescription": "",
                },
                {
                    "teleconsultation_id": 2,
                    "status_normalized": "completed",
                    "medicalspecialty_first": "A",
                    "medicalspecialty": "['A']",
                    "doubts": "y",
                    "casedescription": "",
                    "clinicalexam": "",
                    "diagnostichypothesis": "",
                    "medicalprescription": "",
                },
            ]
        )
        out = build_classification_table(
            df=df,
            target_mode="multi",
            with_code_dict=False,
            min_label_count=2,
            normalize_specialties=False,
        )
        self.assertEqual(len(out), 2)
        self.assertEqual(out.iloc[0]["specialty_labels"], ["A"])
        self.assertEqual(out.iloc[1]["specialty_labels"], ["A"])


if __name__ == "__main__":
    unittest.main()
