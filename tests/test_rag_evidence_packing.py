"""Deterministic evidence packing (no gold, no generation, no download)."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from rag.chunk.types import Chunk
from rag.eval.gold import GoldTarget
from rag.eval.packing_failures import classify_packing_loss
from rag.eval.packing_metrics import evidence_efficiency, score_units
from rag.eval.request_gold import RequestScenario
from rag.eval.request_query import RequestFields
from rag.packing.extract import extract_units, is_atomic_information_model
from rag.packing.hierarchy import is_descendant_path
from rag.packing.pack import NAIVE, UNITS, WHOLE, pack_acquired
from rag.packing.redundancy import mark_redundant_parents
from rag.packing.schema import load_packing_config
from rag.packing.tokens import TokenCounter, count_tokens, context_token_report
from rag.packing.units import make_unit_id, whole_chunk_unit
from rag.retrieval.evidence import (
    ORIGIN_POLICY,
    ORIGIN_REQUEST,
    EvidenceItem,
    LexicalProvenance,
    criterion_origin,
)

ART2_PATH = "Portaria GM/MS nº 10.341 > ANEXO I (RATC) > Art. 2º"
ART3_PATH = "Portaria GM/MS nº 10.341 > ANEXO I (RATC) > Art. 3º"
ART2_TEXT = (
    "Art. 2º O Registro de Solicitação da Teleconsultoria será realizado utilizando "
    "o Modelo de Informação, contendo os seguintes campos:\n"
    "I - dúvida principal, descrita de forma direta, clara e específica;\n"
    "II - relato do caso clínico, contendo informações relevantes, tais como:\n"
    "a) sinais e sintomas;\n"
    "b) histórico clínico;\n"
    "c) resultados de exames, se houver;\n"
    "d) tratamentos em curso;\n"
    "e) evolução clínica; e\n"
    "f) demais observações pertinentes ao caso."
)
ART3_TEXT = (
    "Art. 3º O registro das recomendações do teleconsultor conterá, no mínimo, "
    "as seguintes informações:\n"
    "I - informações gerais da teleconsultoria, incluindo:\n"
    "a) identificador nacional do indivíduo;\n"
    "b) identificador da solicitação;\n"
    "II - identificação do profissional teleconsultor;\n"
    "III - problemas ou diagnósticos avaliados pelo teleconsultor;\n"
    "IV - orientações do teleconsultor, compreendendo:\n"
    "a) resposta à teleconsultoria;\n"
    "b) orientações técnico-científicas que visem apoiar a tomada de decisão "
    "clínica do profissional solicitante, sem caráter de prescrição direta ao paciente."
)


def _chunk(**overrides) -> Chunk:
    row = dict(
        chunk_id="ratc:00:aaa",
        document_id="gm-ms-portaria-10341-2026-ratc",
        guidance_role="normative",
        title="Portaria",
        authority="MS",
        jurisdiction="BR-national",
        source_url="https://example.invalid/ratc",
        publication_date="2026-03-12",
        page_start=1,
        page_end=2,
        section="Art. 2º",
        section_path=ART2_PATH,
        text=ART2_TEXT,
        char_count=len(ART2_TEXT),
        split_index=0,
        split_count=1,
        exceeds_max_atomic=False,
        config_id="chunk_v1",
    )
    row.update(overrides)
    row["char_count"] = len(row["text"])
    return Chunk(**row)


def _item(chunk: Chunk, origins: tuple[str, ...], rank: int = 1) -> EvidenceItem:
    return EvidenceItem(
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        title=chunk.title,
        section=chunk.section,
        section_path=chunk.section_path,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        guidance_role=chunk.guidance_role,
        publication_date=chunk.publication_date,
        text=chunk.text,
        char_count=chunk.char_count,
        origins=origins,
        lexical=(LexicalProvenance(origin=origins[0], rank=rank, score=1.0 / rank),),
    )


class PackingConfigAndLeakageTests(unittest.TestCase):
    def test_frozen_budgets_and_no_scenario_ids(self) -> None:
        cfg = load_packing_config()
        self.assertEqual(cfg.packing_set_id, "packing_v1")
        self.assertEqual(cfg.character_budgets, (6000, 8000, 10000, 12000))
        self.assertEqual(
            cfg.strategies,
            ("naive_prefix", "criterion_whole_chunk", "criterion_evidence_unit"),
        )
        packing_dir = Path(__file__).resolve().parent.parent / "rag" / "packing"
        runtime = packing_dir / "pack.py"
        blob = runtime.read_text(encoding="utf-8")
        self.assertNotIn("request_retrieval_gold", blob)
        self.assertNotIn("from rag.eval.request_gold", blob)
        yaml_blob = cfg.path.read_text(encoding="utf-8")
        self.assertNotIn("req-", yaml_blob)


class ExtractAndProvenanceTests(unittest.TestCase):
    def test_unit_ids_deterministic_and_map_to_chunk(self) -> None:
        chunk = _chunk()
        item = _item(chunk, (ORIGIN_POLICY,))
        a = whole_chunk_unit(item, source_url=chunk.source_url)
        b = whole_chunk_unit(item, source_url=chunk.source_url)
        self.assertEqual(a.evidence_unit_id, b.evidence_unit_id)
        self.assertEqual(a.evidence_unit_id, make_unit_id(chunk.chunk_id, 0, len(chunk.text)))
        self.assertEqual(a.chunk_id, chunk.chunk_id)
        self.assertEqual(a.source_url, chunk.source_url)
        self.assertEqual(a.text, chunk.text)

    def test_art2_stays_atomic_legal_list(self) -> None:
        self.assertTrue(is_atomic_information_model(ART2_PATH))
        chunk = _chunk()
        units = extract_units(_item(chunk, (ORIGIN_POLICY,)))
        self.assertEqual(len(units), 1)
        self.assertTrue(units[0].whole_chunk)
        self.assertIn("a) sinais e sintomas", units[0].text)
        self.assertIn("II - relato do caso clínico", units[0].text)

    def test_art3_splits_roman_clauses_without_paraphrase(self) -> None:
        chunk = _chunk(
            chunk_id="ratc:00:art3",
            section="Art. 3º",
            section_path=ART3_PATH,
            text=ART3_TEXT,
        )
        units = extract_units(
            _item(chunk, (criterion_origin("teleconsultor_response_boundaries"),))
        )
        self.assertGreaterEqual(len(units), 3)
        joined = "".join(u.text for u in units)
        self.assertNotIn("resumo", joined.lower())
        for unit in units:
            self.assertIn(unit.text, ART3_TEXT)
            if unit.span.governing_prefix:
                self.assertIn(unit.span.governing_prefix, ART3_TEXT)
                self.assertTrue(unit.packed_text.startswith("Art. 3º") or "Art. 3º" in unit.text)
        last = units[-1]
        self.assertIn("prescrição direta", last.text)
        self.assertIn("Art. 3º", last.packed_text)

    def test_no_mid_unit_truncation(self) -> None:
        cfg = load_packing_config()
        art2 = _item(_chunk(), (ORIGIN_POLICY,))
        art3 = _item(
            _chunk(chunk_id="art3", section_path=ART3_PATH, text=ART3_TEXT, section="Art. 3º"),
            (criterion_origin("teleconsultor_response_boundaries"),),
        )
        packed = pack_acquired(
            (art2, art3),
            strategy=UNITS,
            max_chars=1200,
            config=cfg,
            applicable_criterion_ids=("teleconsultor_response_boundaries",),
            criterion_queries={"teleconsultor_response_boundaries": "prescrição direta"},
            core_keys=frozenset({("gm-ms-portaria-10341-2026-ratc", ART2_PATH)}),
            criterion_order=("teleconsultor_response_boundaries",),
        )
        for unit in packed.packed:
            self.assertEqual(unit.packed_char_count, len(unit.packed_text))
            self.assertTrue(unit.text)
            self.assertEqual(unit.text, ART2_TEXT if unit.whole_chunk else unit.text)


class RedundancyAndAllocationTests(unittest.TestCase):
    def test_parent_not_dropped_when_criterion_is_unique(self) -> None:
        cfg = load_packing_config()
        parent = whole_chunk_unit(
            _item(
                _chunk(
                    chunk_id="p",
                    document_id="ms-ufrgs-manual-telessaude-telerregulacao-2013",
                    section_path="TELERREGULAÇÃO > 2.1 Avaliação da Solicitação",
                    text="Figura 3 - Avaliação da solicitação. Primeira etapa da telerregulação.",
                    guidance_role="complementary",
                ),
                (criterion_origin("telerregulation_evaluation"),),
            )
        )
        child = whole_chunk_unit(
            _item(
                _chunk(
                    chunk_id="c",
                    document_id="ms-ufrgs-manual-telessaude-telerregulacao-2013",
                    section_path="TELERREGULAÇÃO > 2.1 Avaliação da Solicitação > 2.1.3 Formato",
                    text="Formato síncrono ou assíncrono da solicitação.",
                    guidance_role="complementary",
                ),
                (criterion_origin("request_format"),),
            )
        )
        marked = mark_redundant_parents((parent, child), cfg)
        by_id = {u.chunk_id: u for u in marked}
        self.assertFalse(by_id["p"].deprioritized_parent)

    def test_figure_parent_deprioritized_when_leaf_shares_criterion(self) -> None:
        cfg = load_packing_config()
        parent = whole_chunk_unit(
            _item(
                _chunk(
                    chunk_id="p",
                    document_id="doc",
                    section_path="A > 2.1",
                    text="Figura 3 - diagrama curto.",
                    guidance_role="complementary",
                ),
                (criterion_origin("request_scope"),),
            )
        )
        child = whole_chunk_unit(
            _item(
                _chunk(
                    chunk_id="c",
                    document_id="doc",
                    section_path="A > 2.1 > 2.1.1 Escopo",
                    text="Escopo da solicitação de telessaúde na atenção primária.",
                    guidance_role="complementary",
                ),
                (criterion_origin("request_scope"),),
            )
        )
        marked = mark_redundant_parents((parent, child), cfg)
        by_id = {u.chunk_id: u for u in marked}
        self.assertTrue(by_id["p"].deprioritized_parent)
        self.assertFalse(by_id["c"].deprioritized_parent)

    def test_breadth_before_redundant_same_criterion(self) -> None:
        cfg = load_packing_config()
        policy = _item(_chunk(), (ORIGIN_POLICY,))
        focus_a = _item(
            _chunk(
                chunk_id="f1",
                document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
                section_path="MONTAGEM DA SOLICITAÇÃO > 2.2 Foco Principal e Focos Secundários",
                text="foco principal e focos secundários pergunta ampla",
                guidance_role="complementary",
            ),
            (criterion_origin("focus_primary_secondary"),),
            rank=1,
        )
        focus_b = _item(
            _chunk(
                chunk_id="f2",
                document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
                section_path="MONTAGEM DA SOLICITAÇÃO > 2.2 extra",
                text="mais texto sobre foco principal repetido " + ("x" * 400),
                guidance_role="complementary",
            ),
            (criterion_origin("focus_primary_secondary"),),
            rank=3,
        )
        scope = _item(
            _chunk(
                chunk_id="s1",
                document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
                section_path="MONTAGEM DA SOLICITAÇÃO > 2.2.1 Escopo",
                text="escopo da solicitação de telessaúde atenção primária",
                guidance_role="complementary",
            ),
            (criterion_origin("request_scope"),),
            rank=1,
        )
        packed = pack_acquired(
            (policy, focus_a, focus_b, scope),
            strategy=WHOLE,
            max_chars=len(ART2_TEXT) + 250,
            config=cfg,
            applicable_criterion_ids=("focus_primary_secondary", "request_scope"),
            criterion_queries={
                "focus_primary_secondary": "foco principal focos secundários",
                "request_scope": "escopo telessaúde atenção primária",
            },
            core_keys=frozenset({("gm-ms-portaria-10341-2026-ratc", ART2_PATH)}),
            criterion_order=("focus_primary_secondary", "request_scope"),
        )
        sections = {u.section_path for u in packed.packed}
        self.assertIn(ART2_PATH, sections)
        self.assertIn(focus_a.section_path, sections)
        self.assertIn(scope.section_path, sections)

    def test_universal_art2_preserved_and_complementary_not_globally_dropped(self) -> None:
        cfg = load_packing_config()
        policy = _item(_chunk(), (ORIGIN_POLICY,))
        complementary = _item(
            _chunk(
                chunk_id="comp",
                document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
                section_path="MONTAGEM DA SOLICITAÇÃO > 2.4 Formato",
                text="formato da solicitação síncrona ou assíncrona " + ("y" * 50),
                guidance_role="complementary",
            ),
            (criterion_origin("request_format"),),
        )
        packed = pack_acquired(
            (policy, complementary),
            strategy=WHOLE,
            max_chars=5000,
            config=cfg,
            applicable_criterion_ids=("request_format",),
            criterion_queries={"request_format": "formato síncrona assíncrona"},
            core_keys=frozenset({("gm-ms-portaria-10341-2026-ratc", ART2_PATH)}),
            criterion_order=("request_format",),
        )
        roles = {u.guidance_role for u in packed.packed}
        self.assertIn("normative", roles)
        self.assertIn("complementary", roles)
        self.assertTrue(any(ORIGIN_POLICY in u.origins for u in packed.packed))

    def test_naive_vs_criterion_uses_same_items(self) -> None:
        cfg = load_packing_config()
        items = (
            _item(_chunk(), (ORIGIN_POLICY, ORIGIN_REQUEST)),
            _item(
                _chunk(chunk_id="fmt", section_path="2.4 Formato", text="formato síncrona " * 20,
                       document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
                       guidance_role="complementary"),
                (criterion_origin("request_format"),),
            ),
        )
        naive = pack_acquired(
            items, strategy=NAIVE, max_chars=8000, config=cfg,
            applicable_criterion_ids=("request_format",),
            criterion_queries={"request_format": "formato"},
            core_keys=frozenset({("gm-ms-portaria-10341-2026-ratc", ART2_PATH)}),
            criterion_order=("request_format",),
        )
        whole = pack_acquired(
            items, strategy=WHOLE, max_chars=8000, config=cfg,
            applicable_criterion_ids=("request_format",),
            criterion_queries={"request_format": "formato"},
            core_keys=frozenset({("gm-ms-portaria-10341-2026-ratc", ART2_PATH)}),
            criterion_order=("request_format",),
        )
        self.assertTrue(naive.packed)
        self.assertTrue(whole.packed)

    def test_larger_budget_does_not_drop_kept_sections(self) -> None:
        cfg = load_packing_config()
        items = (
            _item(_chunk(), (ORIGIN_POLICY,)),
            _item(
                _chunk(
                    chunk_id="leaf",
                    document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
                    section_path="MONTAGEM DA SOLICITAÇÃO > 2.2 Foco Principal e Focos Secundários > 2.2.1 Escopo",
                    text="escopo da solicitação de telessaúde atenção primária " + ("z" * 200),
                    guidance_role="complementary",
                ),
                (criterion_origin("request_scope"),),
            ),
            _item(
                _chunk(
                    chunk_id="parent",
                    document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
                    section_path="MONTAGEM DA SOLICITAÇÃO > 2.2 Foco Principal e Focos Secundários",
                    text="foco principal e focos secundários " + ("escopo da solicitação de telessaúde atenção primária " * 8),
                    guidance_role="complementary",
                ),
                (criterion_origin("focus_primary_secondary"),),
            ),
        )
        kwargs = dict(
            items=items,
            strategy=WHOLE,
            config=cfg,
            applicable_criterion_ids=("request_scope", "focus_primary_secondary"),
            criterion_queries={
                "request_scope": "escopo telessaúde",
                "focus_primary_secondary": "foco principal",
            },
            core_keys=frozenset({("gm-ms-portaria-10341-2026-ratc", ART2_PATH)}),
            criterion_order=("request_scope", "focus_primary_secondary"),
        )
        small = pack_acquired(max_chars=900, **kwargs)
        large = pack_acquired(max_chars=5000, **kwargs)
        small_keys = {u.key() for u in small.packed}
        large_keys = {u.key() for u in large.packed}
        self.assertTrue(small_keys <= large_keys)

    def test_is_descendant_path(self) -> None:
        self.assertTrue(
            is_descendant_path(
                "MONTAGEM DA SOLICITAÇÃO > 2.2 Foco Principal e Focos Secundários",
                "MONTAGEM DA SOLICITAÇÃO > 2.2 Foco Principal e Focos Secundários > 2.2.1 Escopo",
            )
        )
        self.assertFalse(
            is_descendant_path(
                "MONTAGEM DA SOLICITAÇÃO > 2.2 Foco Principal e Focos Secundários",
                "MONTAGEM DA SOLICITAÇÃO > 2.4 Formato",
            )
        )


class MetricsAndTokensTests(unittest.TestCase):
    def test_packed_metrics_and_acquisition_separated(self) -> None:
        scenario = RequestScenario(
            scenario_id="synthetic-unit",
            issues=("missing_exam",),
            fields=RequestFields(doubts="Pergunta?"),
            relevant=(
                GoldTarget("gm-ms-portaria-10341-2026-ratc", ART2_PATH, "primary"),
                GoldTarget("ms-ufrgs-manual-telessaude-solicitacao-2013", "2.1 Motivação", "primary"),
            ),
        )
        packed = (
            whole_chunk_unit(_item(_chunk(), (ORIGIN_POLICY,))),
        )
        cov = score_units(scenario, packed)
        self.assertAlmostEqual(cov.coverage, 0.5)
        self.assertFalse(cov.complete)
        self.assertEqual(cov.missing_primary[0][1], "2.1 Motivação")
        self.assertGreater(evidence_efficiency(1, 800), 0)
        loss = classify_packing_loss(
            document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
            section_path="2.1 Motivação",
            packed=packed,
            evicted=(),
            eviction_reasons=(),
        )
        self.assertEqual(loss, "evidence-unit extraction failure")

    def test_injected_token_counter_no_download(self) -> None:
        class _Enc:
            def __init__(self, n: int) -> None:
                self.ids = list(range(n))

        counter = TokenCounter(lambda text: _Enc(len(text.split()) or 1))
        self.assertEqual(count_tokens("um dois tres", counter), 3)
        cfg = load_packing_config()
        unit = whole_chunk_unit(_item(_chunk(), (ORIGIN_POLICY,)))
        report = context_token_report(
            fields=RequestFields(doubts="Pergunta estruturada?"),
            packed=(unit,),
            config=cfg,
            counter=counter,
        )
        self.assertIsNotNone(report["packed_evidence_tokens"])
        self.assertEqual(report["scaffold_placeholder_tokens"], 400)
        self.assertEqual(report["reserved_output_tokens"], 768)

    def test_no_network(self) -> None:
        def _blocked(*_a, **_k):
            raise AssertionError("network access is not allowed")

        with patch("socket.socket", _blocked):
            load_packing_config()
            extract_units(_item(_chunk(), (ORIGIN_POLICY,)))


if __name__ == "__main__":
    unittest.main()
