"""Offline retrieval, index compatibility, and gold metrics (mocked encoder)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rag.chunk.types import Chunk
from rag.embed.encoder import MappingEncoder, l2_normalize
from rag.embed.text import PASSAGE_PREFIX, QUERY_PREFIX, build_passage_text, build_query_text
from rag.eval.gold import GoldQuery, GoldTarget, load_gold, validate_gold_against_chunks
from rag.eval.metrics import first_rank, score_query
from rag.index.store import IndexError, load_index, write_index
from rag.retrieve.lexical import build_lexical_index, lexical_retrieve
from rag.retrieve.search import retrieve, retrieve_from_vectors
from rag.retrieve.types import RetrieveConfig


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
        text="relato do caso clínico com sinais e sintomas",
        char_count=40,
        split_index=0,
        split_count=1,
        exceeds_max_atomic=False,
        config_id="chunk_v1",
    )
    row.update(overrides)
    row["char_count"] = len(row["text"])
    return Chunk(**row)


class EmbeddingTextTests(unittest.TestCase):
    def test_passage_and_query_prefixes(self) -> None:
        chunk = _chunk()
        passage = build_passage_text(chunk)
        self.assertTrue(passage.startswith(PASSAGE_PREFIX))
        self.assertIn(chunk.title, passage)
        self.assertIn(chunk.section_path, passage)
        self.assertIn(chunk.text, passage)
        self.assertNotIn(chunk.source_url, passage)
        self.assertNotIn(chunk.chunk_id, passage)
        self.assertNotIn(chunk.jurisdiction, passage)
        query = build_query_text("  Como deve ser o caso clínico?  ")
        self.assertTrue(query.startswith(QUERY_PREFIX))
        self.assertEqual(query, "query: Como deve ser o caso clínico?")


class IndexCompatibilityTests(unittest.TestCase):
    def test_fingerprint_rejects_stale_chunk_ids(self) -> None:
        chunks = (
            _chunk(chunk_id="a:00:111"),
            _chunk(
                chunk_id="b:00:222",
                document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
                guidance_role="complementary",
                section="2.1 Motivação",
                section_path="2.1 Motivação",
                text="dúvida real",
            ),
        )
        vectors = l2_normalize(np.eye(2, 8, dtype=np.float32))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_index(
                vectors=vectors,
                chunks=chunks,
                model_id="fake",
                model_revision="test",
                embedding_dim=8,
                chunking_config_id="chunk_v1",
                repo_root=root,
            )
            loaded = load_index(
                repo_root=root,
                chunks=chunks,
                chunking_config_id="chunk_v1",
            )
            self.assertEqual(loaded.vectors.shape, (2, 8))
            stale = (chunks[0], _chunk(chunk_id="changed:00:999", text="novo"))
            with self.assertRaises(IndexError):
                load_index(
                    repo_root=root,
                    chunks=stale,
                    chunking_config_id="chunk_v1",
                )


class RetrievalPolicyTests(unittest.TestCase):
    def test_front_matter_penalty_and_deterministic_order(self) -> None:
        body = _chunk(chunk_id="z:00:body", section="2.1 Motivação", section_path="2.1", text="corpo")
        front = _chunk(
            chunk_id="a:00:front",
            section="front-matter",
            section_path="front-matter",
            text="capa catalogo",
        )
        query = np.array([1.0, 0.0], dtype=np.float32)
        vectors = np.array(
            [
                [0.92, 0.392],  # body, cosine ~0.92
                [1.0, 0.0],  # front-matter, cosine 1.0
            ],
            dtype=np.float32,
        )
        vectors = l2_normalize(vectors)
        hits = retrieve_from_vectors(
            query,
            vectors,
            (body, front),
            config=RetrieveConfig(top_k=2, front_matter_penalty=0.15),
        )
        self.assertEqual(hits[0].chunk_id, body.chunk_id)
        self.assertEqual(hits[0].section, "2.1 Motivação")
        plain = retrieve_from_vectors(
            query,
            vectors,
            (body, front),
            config=RetrieveConfig(top_k=2, front_matter_penalty=0.0),
        )
        self.assertEqual(plain[0].chunk_id, front.chunk_id)

    def test_does_not_filter_complementary_and_keeps_provenance(self) -> None:
        ratc = _chunk(chunk_id="n:00:1")
        manual = _chunk(
            chunk_id="c:00:1",
            document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
            guidance_role="complementary",
            publication_date="2013",
            section="2.2",
            section_path="2.2 Foco",
            text="foco principal",
            page_start=20,
            page_end=22,
        )
        vectors = l2_normalize(np.array([[1.0, 0.0], [0.9, 0.1]], dtype=np.float32))
        query = np.array([1.0, 0.0], dtype=np.float32)
        hits = retrieve_from_vectors(query, vectors, (ratc, manual), config=RetrieveConfig(top_k=2))
        roles = {h.guidance_role for h in hits}
        self.assertIn("normative", roles)
        self.assertIn("complementary", roles)
        comp = next(h for h in hits if h.guidance_role == "complementary")
        self.assertEqual(comp.document_id, manual.document_id)
        self.assertEqual(comp.page_start, 20)
        self.assertEqual(comp.publication_date, "2013")
        self.assertEqual(comp.section_path, "2.2 Foco")

    def test_mapping_encoder_retrieve_uses_query_prefix(self) -> None:
        chunk = _chunk()
        passage = build_passage_text(chunk)
        qtext = build_query_text("sinais")
        mapping = {
            passage: l2_normalize(np.array([[1.0, 0.0]], dtype=np.float32))[0],
            qtext: l2_normalize(np.array([[1.0, 0.0]], dtype=np.float32))[0],
        }
        encoder = MappingEncoder(mapping, embedding_dim=2)
        vectors = encoder.encode([passage])
        hits = retrieve(
            "sinais",
            encoder=encoder,
            vectors=vectors,
            chunks=(chunk,),
            config=RetrieveConfig(top_k=1, front_matter_penalty=0.0),
        )
        self.assertEqual(hits[0].chunk_id, chunk.chunk_id)

    def test_normalized_inner_product_is_cosine(self) -> None:
        a = l2_normalize(np.array([[3.0, 4.0]], dtype=np.float32))
        self.assertAlmostEqual(float(np.linalg.norm(a)), 1.0, places=5)
        self.assertAlmostEqual(float((a @ a.T).item()), 1.0, places=5)


class MetricsTests(unittest.TestCase):
    def test_recall_and_mrr_multiple_relevant_sections(self) -> None:
        query = GoldQuery(
            query_id="q1",
            query="caso clínico",
            category="ratc_normative",
            relevant=(
                GoldTarget("doc-a", "Art. 2º", "primary"),
                GoldTarget("doc-b", "2.1 Motivação", "primary"),
                GoldTarget("doc-c", "2.2", "supporting"),
            ),
        )
        hits = (
            _hit("doc-x", "other", 1),
            _hit("doc-b", "2.1 Motivação", 2),
            _hit("doc-a", "Art. 2º", 3),
        )
        metrics = score_query(query, hits, (1, 3, 5))
        self.assertFalse(metrics.hit_primary_at[1])
        self.assertTrue(metrics.hit_primary_at[3])
        self.assertEqual(metrics.first_primary_rank, 2)
        self.assertAlmostEqual(metrics.mrr_primary, 0.5)
        self.assertEqual(first_rank(hits, query.keys(primary_only=True)), 2)

    def test_committed_gold_has_expected_size(self) -> None:
        gold = load_gold()
        self.assertGreaterEqual(len(gold.queries), 20)
        self.assertLessEqual(len(gold.queries), 30)
        cats = {q.category for q in gold.queries}
        self.assertEqual(cats, {"ratc_normative", "solicitation", "telerregulation"})


class LexicalAndIgnoreTests(unittest.TestCase):
    def test_lexical_prefers_overlapping_section(self) -> None:
        a = _chunk(text="relato do caso clínico sinais e sintomas histórico clínico")
        b = _chunk(
            chunk_id="other:00:1",
            document_id="ms-ufrgs-manual-telessaude-telerregulacao-2013",
            guidance_role="complementary",
            section="2.2",
            section_path="2.2 Escolha",
            text="escolha do teleconsultor carga horária férias",
        )
        index = build_lexical_index((a, b))
        hits = lexical_retrieve(
            "sinais e sintomas do caso clínico",
            index,
            config=RetrieveConfig(top_k=2, front_matter_penalty=0.0),
        )
        self.assertEqual(hits[0].chunk_id, a.chunk_id)

    def test_index_artifacts_are_gitignored(self) -> None:
        gitignore = (Path(__file__).resolve().parent.parent / ".gitignore").read_text(
            encoding="utf-8"
        )
        self.assertIn("rag/index/*/", gitignore)
        self.assertIn("rag/**/*.npy", gitignore)
        self.assertNotIn("\nrag/index/\n", "\n" + gitignore)

    def test_no_network_for_vector_search(self) -> None:
        chunks = (_chunk(),)
        vectors = l2_normalize(np.array([[1.0, 0.0]], dtype=np.float32))
        query = np.array([1.0, 0.0], dtype=np.float32)

        def _blocked(*_a, **_k):
            raise AssertionError("network access is not allowed")

        with patch("socket.socket", _blocked):
            hits = retrieve_from_vectors(query, vectors, chunks, config=RetrieveConfig(top_k=1))
        self.assertEqual(len(hits), 1)


def _hit(document_id: str, section_path: str, rank: int):
    from rag.retrieve.types import RetrievalHit

    return RetrievalHit(
        rank=rank,
        score=1.0 / rank,
        chunk_id=f"{document_id}:{rank}",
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


class GoldAgainstLocalChunksTests(unittest.TestCase):
    def test_gold_paths_exist_when_chunks_are_present(self) -> None:
        from rag.chunk.persist import load_parsed_chunks
        from rag.index.build import CORPUS_IDS

        root = Path(__file__).resolve().parent.parent
        chunks = load_parsed_chunks(repo_root=root, document_ids=CORPUS_IDS)
        if not chunks:
            self.skipTest("chunk JSONL not acquired locally")
        gold = load_gold()
        validate_gold_against_chunks(gold, chunks)


if __name__ == "__main__":
    unittest.main()
