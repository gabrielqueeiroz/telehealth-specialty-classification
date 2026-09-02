"""Request-style retrieval gold, query construction, and coverage metrics."""

from __future__ import annotations

import re
import unittest
from unittest.mock import patch

from rag.chunk.persist import load_parsed_chunks
from rag.chunk.types import Chunk
from rag.eval.gold import GoldTarget, load_gold
from rag.eval.request_gold import load_request_gold, validate_request_gold_against_chunks
from rag.eval.request_metrics import score_request_scenario
from rag.eval.request_query import (
    COMPLETENESS_AUX_QUERY,
    EMPTY_MARKER,
    RequestFields,
    build_request_query,
)
from rag.eval.request_run import merge_by_best_rank
from rag.index.build import CORPUS_IDS
from rag.retrieve.types import RetrievalHit

PHI_PATTERNS = (
    re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b"),  # CPF-like
    re.compile(r"\bCNS\b", re.I),
    re.compile(r"@"),
    re.compile(r"\bRua\b"),
    re.compile(r"\bJoão\b|\bMaria Silva\b", re.I),
)


def _chunk(**overrides) -> Chunk:
    row = dict(
        chunk_id="doc:00:aaa",
        document_id="gm-ms-portaria-10341-2026-ratc",
        guidance_role="normative",
        title="Portaria",
        authority="MS",
        jurisdiction="BR-national",
        source_url="https://example.invalid/ratc",
        publication_date="2026-03-12",
        page_start=1,
        page_end=1,
        section="Art. 2º",
        section_path="Portaria GM/MS nº 10.341 > ANEXO I (RATC) > Art. 2º",
        text="dúvida principal relato do caso sinais e sintomas",
        char_count=40,
        split_index=0,
        split_count=1,
        exceeds_max_atomic=False,
        config_id="chunk_v1",
    )
    row.update(overrides)
    row["char_count"] = len(row["text"])
    return Chunk(**row)


def _hit(document_id: str, section_path: str, rank: int, chunk_id: str | None = None) -> RetrievalHit:
    return RetrievalHit(
        rank=rank,
        score=1.0 / rank,
        chunk_id=chunk_id or f"{document_id}:{rank}",
        document_id=document_id,
        guidance_role="normative",
        publication_date="2026-03-12",
        title="t",
        section=section_path.split(">")[-1].strip(),
        section_path=section_path,
        page_start=1,
        page_end=1,
        text="x",
        char_count=1,
    )


class RequestQueryTests(unittest.TestCase):
    def test_explicit_keeps_empty_marker(self) -> None:
        fields = RequestFields(doubts="Como ajustar?", casedescription="", clinicalexam=None)
        text = build_request_query(fields, empty_policy="explicit")
        self.assertIn("Dúvida principal: Como ajustar?", text)
        self.assertIn(f"Descrição do caso: {EMPTY_MARKER}", text)
        self.assertIn(f"Exame clínico: {EMPTY_MARKER}", text)
        self.assertIn("Hipótese diagnóstica:", text)

    def test_omit_drops_empty_fields(self) -> None:
        fields = RequestFields(doubts="Pergunta clara", medicalprescription="Losartana 50 mg")
        text = build_request_query(fields, empty_policy="omit")
        self.assertIn("Dúvida principal: Pergunta clara", text)
        self.assertIn("Prescrição/tratamento informado: Losartana 50 mg", text)
        self.assertNotIn("Exame clínico", text)
        self.assertNotIn(EMPTY_MARKER, text)

    def test_deterministic_and_labeled(self) -> None:
        fields = RequestFields(doubts="A", casedescription="B")
        a = build_request_query(fields, empty_policy="explicit")
        b = build_request_query(fields, empty_policy="explicit")
        self.assertEqual(a, b)
        self.assertTrue(a.startswith("Dúvida principal:"))


class RequestGoldAndMetricsTests(unittest.TestCase):
    def test_gold_size_and_separate_from_document_benchmark(self) -> None:
        requests = load_request_gold()
        documents = load_gold()
        self.assertEqual(len(documents.queries), 27)
        self.assertGreaterEqual(len(requests.scenarios), 15)
        self.assertLessEqual(len(requests.scenarios), 20)
        self.assertEqual(requests.benchmark, "request_style")
        self.assertTrue(any(len(s.primary()) > 1 for s in requests.scenarios))
        self.assertNotIn("req-", COMPLETENESS_AUX_QUERY)
        self.assertIn("relato do caso", COMPLETENESS_AUX_QUERY.lower())

    def test_no_phi_in_fixtures(self) -> None:
        gold = load_request_gold()
        blob = gold.path.read_text(encoding="utf-8")
        for pattern in PHI_PATTERNS:
            self.assertIsNone(pattern.search(blob), msg=pattern.pattern)

    def test_coverage_and_any_evidence(self) -> None:
        from rag.eval.request_gold import RequestScenario
        from rag.eval.request_query import RequestFields

        scenario = RequestScenario(
            scenario_id="s",
            issues=("missing_exam",),
            fields=RequestFields(doubts="x"),
            relevant=(
                GoldTarget("doc-a", "Art. 2º", "primary"),
                GoldTarget("doc-b", "2.2", "primary"),
            ),
        )
        hits = (
            _hit("doc-x", "other", 1),
            _hit("doc-a", "Art. 2º", 2),
            _hit("doc-z", "noise", 3),
            _hit("doc-y", "noise2", 4),
            _hit("doc-b", "2.2", 5),
        )
        metrics = score_request_scenario(scenario, hits, (3, 5))
        self.assertTrue(metrics.any_evidence_at[3])
        self.assertAlmostEqual(metrics.coverage_at[3], 0.5)
        self.assertTrue(metrics.any_evidence_at[5])
        self.assertAlmostEqual(metrics.coverage_at[5], 1.0)
        self.assertEqual(metrics.first_primary_rank, 2)
        self.assertAlmostEqual(metrics.mrr_primary, 0.5)

    def test_merge_best_rank_deterministic(self) -> None:
        a = (_hit("d", "s", 3, chunk_id="c1"),)
        b = (_hit("d", "s", 1, chunk_id="c1"), _hit("e", "t", 2, chunk_id="c2"))
        fused = merge_by_best_rank(a, b, top_k=2)
        self.assertEqual(fused[0].chunk_id, "c1")
        self.assertEqual(fused[0].rank, 1)
        again = merge_by_best_rank(a, b, top_k=2)
        self.assertEqual([h.chunk_id for h in fused], [h.chunk_id for h in again])

    def test_no_network_and_provenance(self) -> None:
        hit = _hit("gm-ms-portaria-10341-2026-ratc", "Art. 2º", 1)
        self.assertEqual(hit.document_id, "gm-ms-portaria-10341-2026-ratc")
        self.assertEqual(hit.page_start, 1)

        def _blocked(*_a, **_k):
            raise AssertionError("network access is not allowed")

        with patch("socket.socket", _blocked):
            fused = merge_by_best_rank((hit,), (), top_k=1)
        self.assertEqual(fused[0].chunk_id, hit.chunk_id)

    def test_scenarios_never_enter_corpus(self) -> None:
        gold = load_request_gold()
        from pathlib import Path

        root = Path(__file__).resolve().parent.parent
        chunks = load_parsed_chunks(repo_root=root, document_ids=CORPUS_IDS)
        if not chunks:
            self.skipTest("chunk JSONL not acquired locally")
        validate_request_gold_against_chunks(gold, chunks)
        corpus = "\n".join(c.text for c in chunks)
        for scenario in gold.scenarios:
            self.assertNotIn(scenario.scenario_id, corpus)
            doubt = scenario.fields.value("doubts")
            if len(doubt) > 40:
                self.assertNotIn(doubt, corpus)


if __name__ == "__main__":
    unittest.main()
