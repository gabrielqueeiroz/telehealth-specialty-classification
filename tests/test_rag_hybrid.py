"""Reciprocal Rank Fusion: ranks, not raw scores; no E5 download."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from rag.chunk.types import Chunk
from rag.embed.encoder import MappingEncoder, l2_normalize
from rag.eval.compare import classify_rank_change, served_metrics
from rag.eval.gold import GoldQuery, GoldTarget, load_gold
from rag.eval.metrics import score_query
from rag.retrieve.hybrid import fuse_hits, hybrid_retrieve, rrf_contribution
from rag.retrieve.lexical import build_lexical_index
from rag.retrieve.types import RetrieveConfig, RetrievalHit


def _chunk(**overrides) -> Chunk:
    row = dict(
        chunk_id="doc:00:aaa",
        document_id="gm-ms-portaria-10341-2026-ratc",
        guidance_role="normative",
        title="Portaria GM/MS nº 10.341",
        authority="Ministério da Saúde",
        jurisdiction="BR-national",
        source_url="https://example.invalid/ratc",
        publication_date="2026-03-12",
        page_start=1,
        page_end=1,
        section="Art. 2º",
        section_path="ANEXO I (RATC) > Art. 2º",
        text="relato do caso clínico",
        char_count=20,
        split_index=0,
        split_count=1,
        exceeds_max_atomic=False,
        config_id="chunk_v1",
    )
    row.update(overrides)
    row["char_count"] = len(row["text"])
    return Chunk(**row)


def _hit(
    chunk_id: str,
    rank: int,
    *,
    score: float = 0.5,
    guidance_role: str = "complementary",
    document_id: str = "doc-a",
    section_path: str = "s",
) -> RetrievalHit:
    return RetrievalHit(
        rank=rank,
        score=score,
        chunk_id=chunk_id,
        document_id=document_id,
        guidance_role=guidance_role,
        publication_date="2013",
        title="t",
        section=section_path,
        section_path=section_path,
        page_start=1,
        page_end=1,
        text="x",
        char_count=1,
    )


class RRFUnitTests(unittest.TestCase):
    def test_one_based_contribution(self) -> None:
        self.assertAlmostEqual(rrf_contribution(1, rrf_k=60), 1.0 / 61.0)
        with self.assertRaises(ValueError):
            rrf_contribution(0, rrf_k=60)

    def test_deterministic_fusion_and_tie_break(self) -> None:
        lexical = (_hit("b", 1, score=0.9), _hit("a", 2, score=0.1))
        e5 = (_hit("a", 1, score=0.99), _hit("b", 2, score=0.11))
        first = fuse_hits(lexical=lexical, e5=e5, rrf_k=60, top_k=2)
        second = fuse_hits(lexical=lexical, e5=e5, rrf_k=60, top_k=2)
        self.assertEqual([h.chunk_id for h in first], [h.chunk_id for h in second])
        # Equal RRF (both have ranks 1 and 2 across lists): tie-break by chunk_id.
        self.assertAlmostEqual(first[0].score, first[1].score)
        self.assertEqual([h.chunk_id for h in first], ["a", "b"])
        self.assertEqual(first[0].rank, 1)
        self.assertEqual(first[1].rank, 2)

    def test_missing_candidate_in_one_retriever(self) -> None:
        lexical = (_hit("only-lex", 1, score=0.4),)
        e5 = (_hit("only-e5", 1, score=0.9),)
        fused = fuse_hits(lexical=lexical, e5=e5, rrf_k=60, top_k=2)
        ids = {h.chunk_id: h for h in fused}
        self.assertIn("only-lex", ids)
        self.assertIn("only-e5", ids)
        self.assertEqual(ids["only-lex"].lexical_rank, 1)
        self.assertIsNone(ids["only-lex"].e5_rank)
        self.assertEqual(ids["only-e5"].e5_rank, 1)
        self.assertIsNone(ids["only-e5"].lexical_rank)
        self.assertAlmostEqual(ids["only-lex"].score, 1.0 / 61.0)

    def test_duplicate_chunk_ids_use_best_rank(self) -> None:
        lexical = (
            _hit("dup", 5, score=0.2),
            _hit("dup", 2, score=0.8),
        )
        fused = fuse_hits(lexical=lexical, e5=(), rrf_k=60, top_k=1)
        self.assertEqual(fused[0].chunk_id, "dup")
        self.assertEqual(fused[0].lexical_rank, 2)
        self.assertAlmostEqual(fused[0].score, 1.0 / 62.0)

    def test_candidate_depth_truncation(self) -> None:
        lexical = tuple(_hit(f"l{i}", i, score=1.0 / i) for i in range(1, 6))
        e5 = (_hit("deep", 1, score=0.99),)
        shallow = fuse_hits(lexical=lexical[:2], e5=(), rrf_k=60, top_k=3)
        self.assertEqual([h.chunk_id for h in shallow], ["l1", "l2"])
        deep = fuse_hits(lexical=lexical, e5=e5, rrf_k=60, top_k=3)
        self.assertEqual(deep[0].chunk_id, "deep")

    def test_preserves_component_ranks_and_scores(self) -> None:
        lexical = (_hit("x", 3, score=0.22),)
        e5 = (_hit("x", 1, score=0.87),)
        fused = fuse_hits(lexical=lexical, e5=e5, rrf_k=60, top_k=1)
        self.assertEqual(fused[0].lexical_rank, 3)
        self.assertAlmostEqual(fused[0].lexical_score or 0.0, 0.22)
        self.assertEqual(fused[0].e5_rank, 1)
        self.assertAlmostEqual(fused[0].e5_score or 0.0, 0.87)
        expected = (1.0 / 63.0) + (1.0 / 61.0)
        self.assertAlmostEqual(fused[0].score, expected)

    def test_does_not_filter_guidance_role(self) -> None:
        lexical = (
            _hit(
                "comp",
                1,
                score=0.5,
                guidance_role="complementary",
                document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
            ),
            _hit(
                "norm",
                2,
                score=0.4,
                guidance_role="normative",
                document_id="gm-ms-portaria-10341-2026-ratc",
            ),
        )
        fused = fuse_hits(lexical=lexical, e5=(), rrf_k=60, top_k=2)
        roles = {h.guidance_role for h in fused}
        self.assertEqual(roles, {"complementary", "normative"})

    def test_no_network_for_fusion(self) -> None:
        lexical = (_hit("a", 1),)
        e5 = (_hit("b", 1),)

        def _blocked(*_a, **_k):
            raise AssertionError("network access is not allowed")

        with patch("socket.socket", _blocked):
            fused = fuse_hits(lexical=lexical, e5=e5, rrf_k=60, top_k=2)
        self.assertEqual(len(fused), 2)


class HybridRetrieveTests(unittest.TestCase):
    def test_hybrid_retrieve_with_mapping_encoder(self) -> None:
        from rag.embed.text import build_passage_text, build_query_text

        lex_chunk = _chunk(
            chunk_id="lex:00:1",
            text="dúvida principal objetiva e específica",
            section="Art. 2º",
            section_path="Art. 2º",
        )
        other = _chunk(
            chunk_id="oth:00:1",
            document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
            guidance_role="complementary",
            text="formato síncrono assíncrono",
            section="2.4 Formato",
            section_path="2.4 Formato",
        )
        chunks = (lex_chunk, other)
        index = build_lexical_index(chunks)
        qtext = build_query_text("formato síncrono")
        mapping = {
            build_passage_text(lex_chunk): l2_normalize(np.array([[0.1, 0.9]], dtype=np.float32))[0],
            build_passage_text(other): l2_normalize(np.array([[0.9, 0.1]], dtype=np.float32))[0],
            qtext: l2_normalize(np.array([[0.9, 0.1]], dtype=np.float32))[0],
        }
        encoder = MappingEncoder(mapping, embedding_dim=2)
        vectors = encoder.encode(
            [build_passage_text(lex_chunk), build_passage_text(other)]
        )
        hits = hybrid_retrieve(
            "formato síncrono",
            lexical_index=index,
            encoder=encoder,
            vectors=vectors,
            chunks=chunks,
            config=RetrieveConfig(top_k=2, candidate_depth=2, rrf_k=60, front_matter_penalty=0.0),
        )
        self.assertEqual(len(hits), 2)
        self.assertTrue(any(h.guidance_role == "complementary" for h in hits))
        self.assertTrue(any(h.e5_rank == 1 for h in hits))


class EvalParityTests(unittest.TestCase):
    def test_metrics_identical_for_same_ranking(self) -> None:
        query = GoldQuery(
            query_id="q",
            query="x",
            category="ratc_normative",
            relevant=(GoldTarget("doc-a", "Art. 2º", "primary"),),
        )
        lexical_hits = (_hit("doc-a:1", 1, document_id="doc-a", section_path="Art. 2º"),)
        hybrid_hits = fuse_hits(lexical=lexical_hits, e5=(), rrf_k=60, top_k=1)
        lex_m = served_metrics(query, lexical_hits)
        hyb_m = served_metrics(query, hybrid_hits)
        self.assertEqual(lex_m.hit_primary_at, hyb_m.hit_primary_at)
        self.assertEqual(lex_m.first_primary_rank, hyb_m.first_primary_rank)
        same = score_query(query, hybrid_hits, (1, 3, 5))
        self.assertTrue(same.hit_primary_at[1])

    def test_rank_change_classifier(self) -> None:
        self.assertEqual(classify_rank_change(4, 2), "improved")
        self.assertEqual(classify_rank_change(2, 2), "unchanged")
        self.assertEqual(classify_rank_change(2, 5), "degraded")
        self.assertEqual(classify_rank_change(None, 8), "improved")
        self.assertEqual(classify_rank_change(3, None), "degraded")
        self.assertEqual(classify_rank_change(None, None), "unchanged")

    def test_gold_file_still_frozen_size(self) -> None:
        gold = load_gold()
        self.assertEqual(len(gold.queries), 27)


if __name__ == "__main__":
    unittest.main()
