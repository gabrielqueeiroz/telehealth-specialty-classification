"""Source-registry parsing and allowlist validation (no network)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rag.sources.schema import REGISTRY_VERSION, SourceDocument
from rag.sources.validation import (
    DEFAULT_REGISTRY_PATH,
    RegistryError,
    acquisition_eligible,
    canonical_source_url,
    load_registry,
    validate_registry,
)

_EXAMPLE_URL = "https://example.invalid/placeholder-manual"
_OTHER_URL = "https://example.invalid/other-manual"


def _row(**overrides) -> dict:
    base = {
        "document_id": "example-placeholder-do-not-ingest",
        "title": "EXAMPLE ONLY — not an official document",
        "authority": "EXAMPLE — not an official authority",
        "jurisdiction": "BR-national",
        "source_url": _EXAMPLE_URL,
        "document_type": "manual",
        "status": "unknown",
        "source_type": "official_guidance",
        "approved": False,
        "notes": "Schema illustration only. Not approved for acquisition.",
    }
    base.update(overrides)
    return base


def _registry(*rows: dict) -> dict:
    return {"registry_version": REGISTRY_VERSION, "documents": list(rows)}


class SourceRegistryValidationTests(unittest.TestCase):
    def test_committed_registry_has_three_approved_official_sources(self) -> None:
        registry = load_registry(DEFAULT_REGISTRY_PATH)
        self.assertEqual(registry.registry_version, REGISTRY_VERSION)
        ids = [doc.document_id for doc in registry.documents]
        self.assertEqual(
            ids,
            [
                "gm-ms-portaria-10341-2026-ratc",
                "ms-ufrgs-manual-telessaude-solicitacao-2013",
                "ms-ufrgs-manual-telessaude-telerregulacao-2013",
            ],
        )
        self.assertEqual(len(registry.acquisition_eligible()), 3)
        ratc = registry.get("gm-ms-portaria-10341-2026-ratc")
        assert ratc is not None
        self.assertEqual(ratc.guidance_role, "normative")
        self.assertEqual(
            ratc.source_url,
            "https://bvsms.saude.gov.br/bvs/saudelegis/gm/2026/prt10341_16_03_2026.html",
        )
        self.assertIsNone(ratc.local_path)
        self.assertIsNone(ratc.sha256)
        for doc in registry.documents:
            self.assertTrue(doc.approved)
            self.assertEqual(doc.source_type, "official_guidance")
            self.assertEqual(doc.status, "active")
            self.assertEqual(doc.approved_by, "gabrielqueeiroz")
            self.assertIsNone(doc.retrieved_at)

    def test_ratc_sorts_before_complementary_manuals(self) -> None:
        registry = load_registry(DEFAULT_REGISTRY_PATH)
        ordered = sorted(
            registry.documents, key=lambda d: d.retrieval_precedence_key()
        )
        self.assertEqual(ordered[0].document_id, "gm-ms-portaria-10341-2026-ratc")
        self.assertTrue(
            all(d.guidance_role == "complementary" for d in ordered[1:])
        )

    def test_empty_documents_list_is_valid(self) -> None:
        registry = validate_registry(_registry())
        self.assertEqual(len(registry.documents), 0)

    def test_unapproved_example_parses_but_is_not_acquisition_eligible(self) -> None:
        registry = validate_registry(_registry(_row()))
        self.assertEqual(len(registry.documents), 1)
        doc = registry.documents[0]
        self.assertFalse(doc.approved)
        self.assertFalse(doc.eligible_for_acquisition)
        self.assertEqual(acquisition_eligible(registry), ())

    def test_approved_source_requires_approved_by_and_is_eligible(self) -> None:
        registry = validate_registry(
            _registry(
                _row(
                    approved=True,
                    approved_by="reviewer",
                    approval_note="example allowlist test",
                    approved_at="2026-09-01",
                    status="active",
                )
            )
        )
        eligible = acquisition_eligible(registry)
        self.assertEqual(len(eligible), 1)
        self.assertEqual(eligible[0].approved_by, "reviewer")

    def test_approved_superseded_source_is_not_eligible(self) -> None:
        registry = validate_registry(
            _registry(
                _row(
                    document_id="old-manual",
                    source_url=_EXAMPLE_URL,
                    version="1",
                    approved=True,
                    approved_by="reviewer",
                    status="superseded",
                ),
                _row(
                    document_id="new-manual",
                    source_url=_EXAMPLE_URL,
                    version="2",
                    approved=True,
                    approved_by="reviewer",
                    status="active",
                    supersedes_document_id="old-manual",
                ),
            )
        )
        ids = {doc.document_id for doc in acquisition_eligible(registry)}
        self.assertEqual(ids, {"new-manual"})

    def test_duplicate_document_id_is_rejected(self) -> None:
        with self.assertRaises(RegistryError) as ctx:
            validate_registry(_registry(_row(), _row(source_url=_OTHER_URL)))
        self.assertTrue(
            any("duplicate id" in err for err in ctx.exception.errors)
        )

    def test_http_url_is_rejected(self) -> None:
        with self.assertRaises(RegistryError) as ctx:
            validate_registry(
                _registry(_row(source_url="http://example.invalid/manual"))
            )
        self.assertTrue(
            any("https" in err for err in ctx.exception.errors)
        )

    def test_invalid_status_is_rejected(self) -> None:
        with self.assertRaises(RegistryError) as ctx:
            validate_registry(_registry(_row(status="draft")))
        self.assertTrue(any("status" in err for err in ctx.exception.errors))

    def test_invalid_jurisdiction_is_rejected(self) -> None:
        with self.assertRaises(RegistryError) as ctx:
            validate_registry(_registry(_row(jurisdiction="Amazonas")))
        self.assertTrue(
            any("jurisdiction" in err for err in ctx.exception.errors)
        )

    def test_state_jurisdiction_am_is_accepted(self) -> None:
        registry = validate_registry(_registry(_row(jurisdiction="AM")))
        self.assertEqual(registry.documents[0].jurisdiction, "AM")

    def test_non_official_source_type_is_rejected(self) -> None:
        with self.assertRaises(RegistryError) as ctx:
            validate_registry(
                _registry(_row(source_type="historical_cases"))
            )
        self.assertTrue(
            any("source_type" in err for err in ctx.exception.errors)
        )

    def test_duplicate_url_without_versions_is_rejected(self) -> None:
        with self.assertRaises(RegistryError) as ctx:
            validate_registry(
                _registry(
                    _row(document_id="first-copy"),
                    _row(document_id="second-copy"),
                )
            )
        self.assertTrue(
            any("duplicate canonical source_url" in err for err in ctx.exception.errors)
        )

    def test_duplicate_url_with_distinct_versions_is_allowed(self) -> None:
        registry = validate_registry(
            _registry(
                _row(document_id="manual-v1", version="2019"),
                _row(document_id="manual-v2", version="2024"),
            )
        )
        self.assertEqual(len(registry.documents), 2)

    def test_url_normalization_detects_trailing_slash_duplicates(self) -> None:
        self.assertEqual(
            canonical_source_url("https://Example.INVALID/placeholder-manual/"),
            canonical_source_url(_EXAMPLE_URL),
        )
        with self.assertRaises(RegistryError):
            validate_registry(
                _registry(
                    _row(document_id="a-one"),
                    _row(
                        document_id="a-two",
                        source_url=_EXAMPLE_URL + "/",
                    ),
                )
            )

    def test_supersedes_must_refer_to_existing_id(self) -> None:
        with self.assertRaises(RegistryError) as ctx:
            validate_registry(
                _registry(_row(supersedes_document_id="does-not-exist"))
            )
        self.assertTrue(
            any("does not refer" in err for err in ctx.exception.errors)
        )

    def test_cannot_supersede_self(self) -> None:
        with self.assertRaises(RegistryError) as ctx:
            validate_registry(
                _registry(
                    _row(
                        document_id="same-id",
                        supersedes_document_id="same-id",
                    )
                )
            )
        self.assertTrue(any("itself" in err for err in ctx.exception.errors))

    def test_approved_true_without_approved_by_is_rejected(self) -> None:
        with self.assertRaises(RegistryError) as ctx:
            validate_registry(_registry(_row(approved=True, status="active")))
        self.assertTrue(
            any("approved_by" in err for err in ctx.exception.errors)
        )

    def test_unknown_field_is_rejected(self) -> None:
        with self.assertRaises(RegistryError) as ctx:
            validate_registry(_registry(_row(extra_field="nope")))
        self.assertTrue(
            any("unknown fields" in err for err in ctx.exception.errors)
        )

    def test_invalid_sha256_is_rejected(self) -> None:
        with self.assertRaises(RegistryError) as ctx:
            validate_registry(_registry(_row(sha256="abc")))
        self.assertTrue(any("sha256" in err for err in ctx.exception.errors))

    def test_local_path_must_be_relative_under_rag_raw(self) -> None:
        with self.assertRaises(RegistryError) as ctx:
            validate_registry(_registry(_row(local_path="/tmp/doc.pdf")))
        joined = " ".join(ctx.exception.errors)
        self.assertIn("relative", joined)

        with self.assertRaises(RegistryError) as ctx2:
            validate_registry(
                _registry(_row(local_path="rag/raw/../secrets/doc.pdf"))
            )
        self.assertTrue(
            any(".." in err for err in ctx2.exception.errors)
        )

        registry = validate_registry(
            _registry(_row(local_path="rag/raw/example-placeholder-do-not-ingest/doc.pdf"))
        )
        self.assertEqual(
            registry.documents[0].local_path,
            "rag/raw/example-placeholder-do-not-ingest/doc.pdf",
        )

    def test_year_only_publication_date_is_accepted(self) -> None:
        registry = validate_registry(_registry(_row(publication_date=2013)))
        self.assertEqual(registry.documents[0].publication_date, "2013")

    def test_iso_publication_date_from_yaml_date_object_is_accepted(self) -> None:
        from datetime import date

        registry = validate_registry(
            _registry(_row(publication_date=date(2026, 3, 12)))
        )
        self.assertEqual(registry.documents[0].publication_date, "2026-03-12")

    def test_invalid_guidance_role_is_rejected(self) -> None:
        with self.assertRaises(RegistryError) as ctx:
            validate_registry(_registry(_row(guidance_role="binding")))
        self.assertTrue(
            any("guidance_role" in err for err in ctx.exception.errors)
        )

    def test_reingestion_key_changes_with_version_and_sha256(self) -> None:
        doc_a = validate_registry(_registry(_row(version="1"))).documents[0]
        doc_b = validate_registry(_registry(_row(version="2"))).documents[0]
        self.assertNotEqual(doc_a.reingestion_key(), doc_b.reingestion_key())
        sha = "a" * 64
        doc_c = validate_registry(
            _registry(_row(version="1", sha256=sha))
        ).documents[0]
        self.assertNotEqual(doc_a.reingestion_key(), doc_c.reingestion_key())
        self.assertIsInstance(doc_c, SourceDocument)

    def test_load_registry_from_temp_file_does_not_touch_network(self) -> None:
        payload = (
            "registry_version: 1\n"
            "documents:\n"
            "  - document_id: example-placeholder-do-not-ingest\n"
            "    title: EXAMPLE ONLY\n"
            "    authority: EXAMPLE\n"
            "    jurisdiction: BR-national\n"
            f"    source_url: {_EXAMPLE_URL}\n"
            "    document_type: manual\n"
            "    status: unknown\n"
            "    source_type: official_guidance\n"
            "    approved: false\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "registry.yaml"
            path.write_text(payload, encoding="utf-8")
            registry = load_registry(path)
        self.assertEqual(len(registry.documents), 1)
        self.assertEqual(registry.path, path)
        self.assertFalse(registry.documents[0].eligible_for_acquisition)


class SourceRegistryCliTests(unittest.TestCase):
    def test_cli_accepts_committed_registry(self) -> None:
        from rag.sources.__main__ import main

        self.assertEqual(main([str(DEFAULT_REGISTRY_PATH)]), 0)


if __name__ == "__main__":
    unittest.main()
