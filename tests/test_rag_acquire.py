"""Local allowlisted PDF import (no network)."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from rag.acquire import (
    AcquisitionError,
    artifact_relpath,
    import_local_document,
    sha256_file,
)
from rag.sources.schema import REGISTRY_VERSION
from rag.sources.validation import validate_registry
from tests.rag_pdf_bytes import eligible_source_row, simple_pdf_bytes


class LocalAcquisitionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.registry = validate_registry(
            {
                "registry_version": REGISTRY_VERSION,
                "documents": [
                    eligible_source_row(),
                    eligible_source_row(
                        document_id="fixture-unapproved",
                        source_url="https://example.invalid/unapproved",
                        approved=False,
                        approved_by=None,
                        status="unknown",
                    ),
                    eligible_source_row(
                        document_id="fixture-superseded",
                        source_url="https://example.invalid/superseded",
                        status="superseded",
                    ),
                ],
            }
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_pdf(self, name: str, text: str = "teleconsultoria") -> Path:
        path = self.root / name
        path.write_bytes(simple_pdf_bytes(text))
        return path

    def test_unknown_document_id_is_rejected(self) -> None:
        pdf = self._write_pdf("a.pdf")
        with self.assertRaises(AcquisitionError) as ctx:
            import_local_document(
                "not-registered",
                pdf,
                registry=self.registry,
                repo_root=self.root,
            )
        self.assertIn("unknown document_id", str(ctx.exception))

    def test_unapproved_and_superseded_are_rejected(self) -> None:
        pdf = self._write_pdf("a.pdf")
        with self.assertRaises(AcquisitionError):
            import_local_document(
                "fixture-unapproved",
                pdf,
                registry=self.registry,
                repo_root=self.root,
            )
        with self.assertRaises(AcquisitionError):
            import_local_document(
                "fixture-superseded",
                pdf,
                registry=self.registry,
                repo_root=self.root,
            )

    def test_sha256_is_deterministic_and_path_is_fixed(self) -> None:
        pdf = self._write_pdf("input.pdf", "ratc fixture")
        expected = hashlib.sha256(pdf.read_bytes()).hexdigest()
        result = import_local_document(
            "fixture-official-manual",
            pdf,
            registry=self.registry,
            repo_root=self.root,
        )
        dest = self.root / artifact_relpath("fixture-official-manual")
        self.assertEqual(result.sha256, expected)
        self.assertEqual(sha256_file(dest), expected)
        self.assertEqual(
            Path(result.destination),
            dest,
        )
        self.assertTrue(result.destination.replace("\\", "/").endswith(
            "rag/raw/fixture-official-manual/source.pdf"
        ))
        manifest = json.loads(
            (dest.parent / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["document_id"], "fixture-official-manual")
        self.assertEqual(manifest["sha256"], expected)
        self.assertEqual(
            manifest["source_url"], "https://example.invalid/fixture-manual"
        )
        self.assertNotIn("teleconsultoria", (dest.parent / "manifest.json").read_text())

    def test_same_bytes_are_idempotent(self) -> None:
        pdf = self._write_pdf("input.pdf")
        first = import_local_document(
            "fixture-official-manual",
            pdf,
            registry=self.registry,
            repo_root=self.root,
        )
        second = import_local_document(
            "fixture-official-manual",
            pdf,
            registry=self.registry,
            repo_root=self.root,
        )
        self.assertEqual(first.sha256, second.sha256)
        self.assertTrue(second.already_present)
        self.assertEqual(second.status, "unchanged")

    def test_different_content_is_not_silently_overwritten(self) -> None:
        first = self._write_pdf("one.pdf", "first")
        second = self._write_pdf("two.pdf", "second")
        import_local_document(
            "fixture-official-manual",
            first,
            registry=self.registry,
            repo_root=self.root,
        )
        with self.assertRaises(AcquisitionError) as ctx:
            import_local_document(
                "fixture-official-manual",
                second,
                registry=self.registry,
                repo_root=self.root,
            )
        self.assertIn("different SHA-256", str(ctx.exception))
        dest = self.root / artifact_relpath("fixture-official-manual")
        self.assertEqual(sha256_file(dest), sha256_file(first))
        forced = import_local_document(
            "fixture-official-manual",
            second,
            registry=self.registry,
            repo_root=self.root,
            force=True,
        )
        self.assertEqual(forced.sha256, sha256_file(second))
        self.assertEqual(forced.status, "replaced")

    def test_unsupported_type_and_non_pdf_magic_fail(self) -> None:
        txt = self.root / "notes.txt"
        txt.write_text("not a pdf", encoding="utf-8")
        with self.assertRaises(AcquisitionError) as ctx:
            import_local_document(
                "fixture-official-manual",
                txt,
                registry=self.registry,
                repo_root=self.root,
            )
        self.assertIn("unsupported file type", str(ctx.exception))
        fake = self.root / "fake.pdf"
        fake.write_text("<html>not pdf</html>", encoding="utf-8")
        with self.assertRaises(AcquisitionError) as ctx2:
            import_local_document(
                "fixture-official-manual",
                fake,
                registry=self.registry,
                repo_root=self.root,
            )
        self.assertIn("%PDF-", str(ctx2.exception))

    def test_network_path_is_rejected(self) -> None:
        with self.assertRaises(AcquisitionError) as ctx:
            import_local_document(
                "fixture-official-manual",
                "https://example.invalid/manual.pdf",
                registry=self.registry,
                repo_root=self.root,
            )
        self.assertIn("network URL", str(ctx.exception))

    def test_cli_imports_without_network(self) -> None:
        from rag.acquire.__main__ import main

        pdf = self._write_pdf("cli.pdf")
        registry_path = self.root / "registry.yaml"
        registry_path.write_text(
            "registry_version: 1\n"
            "documents:\n"
            "  - document_id: fixture-official-manual\n"
            "    title: Fixture\n"
            "    authority: EXAMPLE\n"
            "    jurisdiction: BR-national\n"
            "    source_url: https://example.invalid/fixture-manual\n"
            "    document_type: manual\n"
            "    status: active\n"
            "    source_type: official_guidance\n"
            "    approved: true\n"
            "    approved_by: reviewer\n",
            encoding="utf-8",
        )
        code = main(
            [
                "--document-id",
                "fixture-official-manual",
                "--file",
                str(pdf),
                "--registry",
                str(registry_path),
                "--repo-root",
                str(self.root),
            ]
        )
        self.assertEqual(code, 0)
        self.assertTrue(
            (self.root / artifact_relpath("fixture-official-manual")).is_file()
        )


if __name__ == "__main__":
    unittest.main()
