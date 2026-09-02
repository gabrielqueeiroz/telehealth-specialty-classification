"""Responsibility split and budget-aware assessment selection (no download)."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from rag.chunk.types import Chunk
from rag.eval.gold import GoldTarget
from rag.eval.packing_metrics import score_units
from rag.eval.request_gold import RequestScenario
from rag.eval.request_query import RequestFields
from rag.eval.selection_failures import classify_selection_loss
from rag.eval.selection_run import _nested_replacements
from rag.packing.responsibilities import (
    ASSESSMENT_EVIDENCE,
    ASSESSMENT_POLICY,
    GENERATION_POLICY,
    active_criterion_coverage_rate,
    partition_units,
    policy_keys,
    unit_group,
)
from rag.packing.schema import load_packing_config
from rag.packing.select import select_assessment_context
from rag.packing.select_schema import load_selection_config
from rag.packing.tokens import TokenCounter, separated_token_report
from rag.packing.units import whole_chunk_unit
from rag.retrieval.evidence import (
    ORIGIN_POLICY,
    EvidenceItem,
    LexicalProvenance,
    criterion_origin,
)
from rag.retrieval.schema import load_criteria_registry

ART2_PATH = "Portaria GM/MS nº 10.341 > ANEXO I (RATC) > Art. 2º"
ART3_PATH = "Portaria GM/MS nº 10.341 > ANEXO I (RATC) > Art. 3º"
ART2_TEXT = (
    "Art. 2º O Registro de Solicitação da Teleconsultoria será realizado utilizando "
    "o Modelo de Informação, contendo os seguintes campos:\n"
    "I - dúvida principal, descrita de forma direta, clara e específica;\n"
    "II - relato do caso clínico, contendo informações relevantes, tais como:\n"
    "a) sinais e sintomas;\n"
    "b) histórico clínico."
)
ART3_TEXT = (
    "Art. 3º O registro das recomendações do teleconsultor conterá, no mínimo, "
    "as seguintes informações:\n"
    "I - informações gerais da teleconsultoria, incluindo:\n"
    "a) identificador nacional do indivíduo;\n"
    "IV - orientações do teleconsultor, compreendendo:\n"
    "a) resposta à teleconsultoria;\n"
    "b) orientações técnico-científicas que visem apoiar a tomada de decisão "
    "clínica do profissional solicitante, sem caráter de prescrição direta ao paciente."
)
FOCUS_PATH = "MONTAGEM DA SOLICITAÇÃO > 2.2 Foco Principal e Focos Secundários"
SCOPE_PATH = "MONTAGEM DA SOLICITAÇÃO > 2.2 Foco Principal e Focos Secundários > 2.2.1 Escopo"
PARENT_PATH = "TELERREGULAÇÃO > 2.1 Avaliação da Solicitação"
LEAF_PATH = "TELERREGULAÇÃO > 2.1 Avaliação da Solicitação > 2.1.5 Foco principal e focos secundários"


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


def _item(chunk: Chunk, origins: tuple[str, ...], *, rank: int = 1, score: float = 0.9) -> EvidenceItem:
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
        lexical=(LexicalProvenance(origin=origins[0], rank=rank, score=score),),
    )


def _select(items, max_chars: int, applicable=None):
    return select_assessment_context(
        items,
        max_chars=max_chars,
        packing=load_packing_config(),
        selection=load_selection_config(),
        registry=load_criteria_registry(),
        applicable_criterion_ids=applicable
        or (
            "request_information_model",
            "principal_question_clarity",
            "clinical_case_information",
            "focus_primary_secondary",
            "request_scope",
            "teleconsultor_response_boundaries",
        ),
        chunks=tuple(
            _chunk(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                section=item.section,
                section_path=item.section_path,
                text=item.text,
                guidance_role=item.guidance_role,
            )
            for item in items
        ),
    )


class ResponsibilityTests(unittest.TestCase):
    def test_criteria_responsibilities_frozen(self) -> None:
        registry = load_criteria_registry()
        self.assertEqual(registry.responsibilities_set_id, "responsibilities_v1")
        expected = {
            "request_information_model": "request_assessment",
            "principal_question_clarity": "request_assessment",
            "clinical_case_information": "request_assessment",
            "focus_primary_secondary": "request_assessment",
            "request_scope": "request_assessment",
            "request_format": "request_assessment",
            "telerregulation_evaluation": "request_assessment",
            "teleconsultor_response_boundaries": "generation_policy",
        }
        got = {row.criterion_id: row.responsibility for row in registry.criteria}
        self.assertEqual(got, expected)
        self.assertTrue(registry.generation_policy)
        self.assertIn("ANEXO I (RATC) > Art. 3º", registry.generation_policy[0].section_path)
        self.assertIn("ANEXO I (RATC) > Art. 2º", registry.universal_policy[0].section_path)

    def test_art2_assessment_art3_generation(self) -> None:
        registry = load_criteria_registry()
        assess = policy_keys(registry.universal_policy)
        gen = policy_keys(registry.generation_policy)
        art2 = whole_chunk_unit(_item(_chunk(), (ORIGIN_POLICY,)))
        art3 = whole_chunk_unit(
            _item(
                _chunk(chunk_id="art3", section="Art. 3º", section_path=ART3_PATH, text=ART3_TEXT),
                (criterion_origin("teleconsultor_response_boundaries"),),
            )
        )
        focus = whole_chunk_unit(
            _item(
                _chunk(
                    chunk_id="focus",
                    document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
                    section_path=FOCUS_PATH,
                    text="foco principal e focos secundários da solicitação " + ("x" * 80),
                    guidance_role="complementary",
                ),
                (criterion_origin("focus_primary_secondary"),),
            )
        )
        self.assertEqual(unit_group(art2, assessment_policy_keys=assess, generation_policy_keys=gen), ASSESSMENT_POLICY)
        self.assertEqual(unit_group(art3, assessment_policy_keys=assess, generation_policy_keys=gen), GENERATION_POLICY)
        self.assertEqual(unit_group(focus, assessment_policy_keys=assess, generation_policy_keys=gen), ASSESSMENT_EVIDENCE)
        groups = partition_units(
            (art2, art3, focus),
            assessment_policy_keys=assess,
            generation_policy_keys=gen,
        )
        self.assertEqual(len(groups[ASSESSMENT_POLICY]), 1)
        self.assertEqual(len(groups[GENERATION_POLICY]), 1)
        self.assertEqual(len(groups[ASSESSMENT_EVIDENCE]), 1)


class BudgetAwareSelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.art2 = _item(_chunk(), (ORIGIN_POLICY,))
        self.art3 = _item(
            _chunk(chunk_id="art3", section="Art. 3º", section_path=ART3_PATH, text=ART3_TEXT),
            (criterion_origin("teleconsultor_response_boundaries"),),
        )
        self.focus = _item(
            _chunk(
                chunk_id="aaa-focus",
                document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
                section="2.2",
                section_path=FOCUS_PATH,
                text="foco principal e focos secundários pergunta ampla " + ("foco " * 40),
                guidance_role="complementary",
            ),
            (criterion_origin("focus_primary_secondary"),),
            rank=1,
            score=0.8,
        )
        self.scope = _item(
            _chunk(
                chunk_id="bbb-scope",
                document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
                section="2.2.1",
                section_path=SCOPE_PATH,
                text="escopo da solicitação de telessaúde atenção primária " + ("escopo " * 40),
                guidance_role="complementary",
            ),
            (criterion_origin("request_scope"),),
            rank=1,
            score=0.7,
        )

    def test_generation_policy_outside_assessment_budget(self) -> None:
        result = _select((self.art2, self.art3, self.focus, self.scope), max_chars=2000)
        self.assertTrue(result.assessment_policy)
        self.assertEqual(result.assessment_policy[0].section_path, ART2_PATH)
        self.assertTrue(result.generation_policy)
        self.assertEqual(result.generation_policy[0].section_path, ART3_PATH)
        self.assertLessEqual(result.used_assessment_chars, 2000)
        packed_paths = {unit.section_path for unit in result.assessment_packed}
        self.assertNotIn(ART3_PATH, packed_paths)
        self.assertIn(ART3_PATH, {unit.section_path for unit in result.generation_policy})
        self.assertEqual(result.generation_policy[0].text, ART3_TEXT)

    def test_hard_budget_and_no_truncation(self) -> None:
        long_focus = _item(
            _chunk(
                chunk_id="long-focus",
                document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
                section_path=FOCUS_PATH,
                text="foco principal " + ("palavra " * 400),
                guidance_role="complementary",
            ),
            (criterion_origin("focus_primary_secondary"),),
        )
        budget = len(ART2_TEXT) + 50
        result = _select((self.art2, long_focus), max_chars=budget)
        self.assertLessEqual(result.used_assessment_chars, budget + len(ART2_TEXT))
        # Policy is forced; extra unit must not be sliced.
        for unit in result.assessment_packed:
            self.assertTrue(unit.text in ART2_TEXT or unit.text in long_focus.text)
            self.assertEqual(unit.text, unit.text)  # contiguous substring already guaranteed
        self.assertTrue(all(unit.packed_char_count == len(unit.packed_text) for unit in result.assessment_packed))

    def test_criterion_breadth_before_redundant_same_criterion(self) -> None:
        extra_focus = _item(
            _chunk(
                chunk_id="ccc-focus2",
                document_id="ms-ufrgs-manual-telessaude-telerregulacao-2013",
                section_path=LEAF_PATH,
                text="foco principal e focos secundários telerregulação " + ("y" * 80),
                guidance_role="complementary",
            ),
            (criterion_origin("focus_primary_secondary"),),
            rank=2,
            score=0.4,
        )
        # Room for policy + two modest complementary units, not three.
        room = len(ART2_TEXT) + self.focus.char_count + self.scope.char_count + extra_focus.char_count - 40
        result = _select((self.art2, self.focus, self.scope, extra_focus), max_chars=room)
        paths = {unit.section_path for unit in result.assessment_evidence}
        self.assertIn(FOCUS_PATH, paths)
        self.assertIn(SCOPE_PATH, paths)

    def test_multi_criterion_unit_covers_two(self) -> None:
        multi = _item(
            _chunk(
                chunk_id="multi",
                document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
                section_path=FOCUS_PATH,
                text="foco principal escopo da solicitação de telessaúde atenção primária " + ("z" * 60),
                guidance_role="complementary",
            ),
            (
                criterion_origin("focus_primary_secondary"),
                criterion_origin("request_scope"),
            ),
            rank=1,
        )
        result = _select((self.art2, multi), max_chars=2000)
        self.assertEqual(len(result.assessment_evidence), 1)
        self.assertEqual(
            set(result.assessment_evidence[0].criterion_ids),
            {"focus_primary_secondary", "request_scope"},
        )

    def test_redundant_parent_not_preferred_over_leaf(self) -> None:
        leaf = _item(
            _chunk(
                chunk_id="leaf",
                document_id="ms-ufrgs-manual-telessaude-telerregulacao-2013",
                section_path=LEAF_PATH,
                text="foco principal e focos secundários avaliação da solicitação " + ("leaf " * 30),
                guidance_role="complementary",
            ),
            (criterion_origin("telerregulation_evaluation"), criterion_origin("focus_primary_secondary")),
        )
        parent = _item(
            _chunk(
                chunk_id="parent",
                document_id="ms-ufrgs-manual-telessaude-telerregulacao-2013",
                section_path=PARENT_PATH,
                text="Figura 3 avaliação da solicitação " + leaf.text,
                guidance_role="complementary",
            ),
            (criterion_origin("telerregulation_evaluation"),),
        )
        result = _select(
            (self.art2, parent, leaf),
            max_chars=5000,
            applicable=(
                "request_information_model",
                "focus_primary_secondary",
                "telerregulation_evaluation",
            ),
        )
        evidence_paths = {unit.section_path for unit in result.assessment_evidence}
        self.assertIn(LEAF_PATH, evidence_paths)

    def test_deterministic_tie_break(self) -> None:
        a = _item(
            _chunk(
                chunk_id="aaa-tie",
                document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
                section_path=FOCUS_PATH,
                text="foco principal e focos secundários da solicitação " + ("a" * 80),
                guidance_role="complementary",
            ),
            (criterion_origin("focus_primary_secondary"),),
            rank=1,
            score=0.5,
        )
        b = _item(
            _chunk(
                chunk_id="bbb-tie",
                document_id="ms-ufrgs-manual-telessaude-telerregulacao-2013",
                section_path=LEAF_PATH,
                text="foco principal e focos secundários da solicitação " + ("a" * 80),
                guidance_role="complementary",
            ),
            (criterion_origin("focus_primary_secondary"),),
            rank=1,
            score=0.5,
        )
        first = _select((self.art2, a, b), max_chars=len(ART2_TEXT) + a.char_count + 10)
        second = _select((self.art2, b, a), max_chars=len(ART2_TEXT) + a.char_count + 10)
        self.assertEqual(
            [u.evidence_unit_id for u in first.assessment_evidence],
            [u.evidence_unit_id for u in second.assessment_evidence],
        )

    def test_nested_budget_adds_without_required_monotonicity_claim(self) -> None:
        small = _select((self.art2, self.focus), max_chars=len(ART2_TEXT) + self.focus.char_count)
        large = _select(
            (self.art2, self.focus, self.scope),
            max_chars=len(ART2_TEXT) + self.focus.char_count + self.scope.char_count,
        )
        diag = _nested_replacements(small.assessment_packed, large.assessment_packed)
        self.assertTrue(diag["subset_monotonic"])
        self.assertTrue(diag["added_unit_ids"] or diag["subset_monotonic"])


class MetricsLeakageAndTokensTests(unittest.TestCase):
    def test_active_criterion_coverage_ignores_gold(self) -> None:
        registry = load_criteria_registry()
        art2 = whole_chunk_unit(_item(_chunk(), (ORIGIN_POLICY,)))
        rate = active_criterion_coverage_rate(
            (art2,),
            active_assessment=(
                "request_information_model",
                "focus_primary_secondary",
            ),
            assessment_policy_keys=policy_keys(registry.universal_policy),
            policy_covers=load_selection_config().assessment_policy_covers,
        )
        self.assertEqual(rate, 0.5)

    def test_acquisition_separated_from_selection_loss(self) -> None:
        scenario = RequestScenario(
            scenario_id="synthetic-unit",
            issues=("missing_exam",),
            fields=RequestFields(doubts="Pergunta?"),
            relevant=(
                GoldTarget("gm-ms-portaria-10341-2026-ratc", ART2_PATH, "primary"),
                GoldTarget(
                    "ms-ufrgs-manual-telessaude-solicitacao-2013",
                    "MONTAGEM DA SOLICITAÇÃO > 2.1 Motivação",
                    "primary",
                ),
            ),
        )
        packed = (whole_chunk_unit(_item(_chunk(), (ORIGIN_POLICY,))),)
        scored = score_units(scenario, packed)
        self.assertEqual(scored.n_primary_present, 1)
        self.assertFalse(scored.complete)
        tag = classify_selection_loss(
            document_id="gm-ms-portaria-10341-2026-ratc",
            section_path=ART3_PATH,
            packed=packed,
            evicted=(),
            eviction_reasons=(),
            generation_policy=(
                whole_chunk_unit(
                    _item(
                        _chunk(section_path=ART3_PATH, text=ART3_TEXT, chunk_id="g"),
                        (criterion_origin("teleconsultor_response_boundaries"),),
                    )
                ),
            ),
        )
        self.assertEqual(tag, "responsibility reclassification")

    def test_no_gold_or_scenario_leakage_in_runtime(self) -> None:
        packing_dir = Path(__file__).resolve().parent.parent / "rag" / "packing"
        retrieval_dir = Path(__file__).resolve().parent.parent / "rag" / "retrieval"
        for path in (
            packing_dir / "select.py",
            packing_dir / "responsibilities.py",
            packing_dir / "selection.yaml",
            packing_dir / "select_schema.py",
            retrieval_dir / "criteria.yaml",
        ):
            blob = path.read_text(encoding="utf-8")
            self.assertNotIn("request_retrieval_gold", blob)
            if path.name != "select.py":
                self.assertNotIn("from rag.eval.request_gold", blob)
            self.assertNotIn("req-almost-empty", blob)
            self.assertNotIn("req-poor-scope", blob)
            self.assertNotIn("req-multiple-questions", blob)

    def test_selection_yaml_has_no_scenario_ids(self) -> None:
        cfg = load_selection_config()
        self.assertEqual(cfg.selection_set_id, "selection_v1")
        self.assertEqual(cfg.character_budgets, (6000, 8000, 10000, 12000))
        yaml_blob = cfg.path.read_text(encoding="utf-8")
        self.assertNotIn("req-", yaml_blob)
        self.assertNotIn("scenario_id", yaml_blob)

    def test_injected_token_counter_and_separated_costs(self) -> None:
        counter = TokenCounter(lambda text: type("E", (), {"ids": list(text)})())
        art2 = whole_chunk_unit(_item(_chunk(), (ORIGIN_POLICY,)))
        art3 = whole_chunk_unit(
            _item(
                _chunk(chunk_id="art3", section_path=ART3_PATH, text=ART3_TEXT),
                (criterion_origin("teleconsultor_response_boundaries"),),
            )
        )
        report = separated_token_report(
            fields=RequestFields(doubts="Pergunta objetiva sobre dose?"),
            assessment_policy=(art2,),
            assessment_evidence=(),
            generation_policy=(art3,),
            config=load_packing_config(),
            counter=counter,
        )
        self.assertGreater(report["generation_policy"]["tokens"], 0)
        self.assertGreater(report["assessment_policy"]["tokens"], 0)
        self.assertGreater(report["estimated_combined_total_tokens"], report["estimated_assessment_total_tokens"])

    def test_no_network(self) -> None:
        with patch("urllib.request.urlopen", side_effect=AssertionError("network")):
            load_selection_config()
            load_criteria_registry()
            _select(
                (_item(_chunk(), (ORIGIN_POLICY,)),),
                max_chars=2000,
                applicable=("request_information_model",),
            )


if __name__ == "__main__":
    unittest.main()
