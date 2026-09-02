"""PDF parse boundary: provenance and deterministic page text (no chunking)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rag.parsing import ParseError, parse_pdf
from rag.sources.schema import REGISTRY_VERSION
from rag.sources.validation import validate_registry
from tests.rag_pdf_bytes import eligible_source_row, simple_pdf_bytes


class PdfParseTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.document = validate_registry(
            {
                "registry_version": REGISTRY_VERSION,
                "documents": [eligible_source_row(guidance_role="normative")],
            }
        ).documents[0]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_extracts_text_and_registry_provenance(self) -> None:
        pdf = self.root / "source.pdf"
        pdf.write_bytes(simple_pdf_bytes("pergunta principal objetiva"))
        parsed = parse_pdf(pdf, self.document)
        self.assertEqual(parsed.document_id, "fixture-official-manual")
        self.assertEqual(parsed.source_url, self.document.source_url)
        self.assertEqual(parsed.guidance_role, "normative")
        self.assertEqual(parsed.extraction_engine, "pypdf")
        self.assertEqual(len(parsed.pages), 1)
        self.assertEqual(parsed.pages[0].page_number, 1)
        self.assertIn("pergunta principal objetiva", parsed.pages[0].text)
        self.assertTrue(parsed.sha256)
        again = parse_pdf(pdf, self.document)
        self.assertEqual(parsed.pages[0].text, again.pages[0].text)
        self.assertEqual(parsed.sha256, again.sha256)

    def test_missing_artifact_fails_clearly(self) -> None:
        with self.assertRaises(ParseError):
            parse_pdf(self.root / "missing.pdf", self.document)


if __name__ == "__main__":
    unittest.main()
