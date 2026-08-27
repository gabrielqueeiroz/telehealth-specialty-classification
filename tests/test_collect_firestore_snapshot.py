import unittest

import pandas as pd

from teleconsultations.collect_firestore_snapshot import (
    _filter_incremental,
    _merge_idempotent,
    _sanitize_for_research,
)


class CollectFirestoreSnapshotTests(unittest.TestCase):
    def test_filter_incremental_keeps_only_new_rows(self):
        df = pd.DataFrame(
            {
                "doc_id": ["a", "b", "c"],
                "updated_at": [
                    "2026-01-01T00:00:00Z",
                    "2026-02-01T00:00:00Z",
                    None,
                ],
            }
        )
        out = _filter_incremental(
            df,
            watermark_field="updated_at",
            previous_watermark_iso="2026-01-15T00:00:00Z",
        )
        self.assertEqual(set(out["doc_id"].tolist()), {"b", "c"})

    def test_merge_idempotent_keeps_latest_by_doc_id(self):
        existing = pd.DataFrame(
            {
                "doc_id": ["x", "y"],
                "updated_at": ["2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"],
                "value": [1, 10],
            }
        )
        incoming = pd.DataFrame(
            {
                "doc_id": ["x", "z"],
                "updated_at": ["2026-02-01T00:00:00Z", "2026-01-15T00:00:00Z"],
                "value": [2, 30],
            }
        )
        out = _merge_idempotent(existing, incoming, watermark_field="updated_at")
        self.assertEqual(len(out), 3)
        x_value = out[out["doc_id"] == "x"]["value"].iloc[0]
        self.assertEqual(int(x_value), 2)

    def test_sanitize_for_research_drops_basic_pii_columns(self):
        df = pd.DataFrame(
            {
                "patient_name": ["Ana"],
                "patient_email": ["ana@email.com"],
                "clinical_text": ["dor toracica"],
            }
        )
        out, dropped = _sanitize_for_research(df)
        self.assertNotIn("patient_name", out.columns)
        self.assertNotIn("patient_email", out.columns)
        self.assertIn("clinical_text", out.columns)
        self.assertIn("patient_name", dropped)
        self.assertIn("patient_email", dropped)


if __name__ == "__main__":
    unittest.main()
