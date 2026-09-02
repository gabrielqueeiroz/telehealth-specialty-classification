"""Two-track evidence assembly: criteria registry, applicability, budget, metrics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag.chunk.types import Chunk
from rag.eval.assembly_failures import classify_missing_primary
from rag.eval.assembly_metrics import aggregate_assembly, score_evidence_set
from rag.eval.gold import GoldTarget
from rag.eval.request_gold import RequestScenario
from rag.eval.request_query import RequestFields
from rag.retrieve.lexical import build_lexical_index
from rag.retrieve.types import RetrievalHit
from rag.retrieval.applicability import applicable_criteria, criterion_applies
from rag.retrieval.assemble import assemble_evidence, load_universal_policy_items
from rag.retrieval.budget import apply_budget
from rag.retrieval.evidence import (
    ORIGIN_POLICY,
    ORIGIN_REQUEST,
    criterion_origin,
    evidence_from_chunk,
    evidence_from_hit,
    merge_evidence,
)
from rag.retrieval.schema import CriteriaError, load_criteria_registry
from rag.retrieval.signals import observe_request

SCENARIO_LEAK_STRINGS = (
    "req-",
    "O que fazer?",
    "Como manejar esse caso",
    "reorganizar a escala",
    "regulação municipal",
    "compra de insumos",
    "Qual vacina priorizar",
    "8,2 mUI",
    "150x95",
    "holter",
    "Mácula hipocrômica",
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
        section_path="Portaria GM/MS nº 10.341 > ANEXO I (RATC) > Art. 2º",
        text="dúvida principal relato do caso sinais e sintomas histórico clínico",
        char_count=40,
        split_index=0,
        split_count=1,
        exceeds_max_atomic=False,
        config_id="chunk_v1",
    )
    row.update(overrides)
    row["char_count"] = len(row["text"])
    return Chunk(**row)


def _hit(chunk: Chunk, rank: int, score: float = 0.5) -> RetrievalHit:
    return RetrievalHit(
        rank=rank,
        score=score,
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        guidance_role=chunk.guidance_role,
        publication_date=chunk.publication_date,
        title=chunk.title,
        section=chunk.section,
        section_path=chunk.section_path,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        text=chunk.text,
        char_count=chunk.char_count,
        lexical_rank=rank,
        lexical_score=score,
    )


def _item(chunk: Chunk, origins: tuple[str, ...], rank: int = 1) -> EvidenceItem:
    return evidence_from_hit(_hit(chunk, rank), origin=origins[0]).__class__(
        **{
            **evidence_from_hit(_hit(chunk, rank), origin=origins[0]).__dict__,
            "origins": origins,
        }
    )


def _scenario(**overrides) -> RequestScenario:
    row = dict(
        scenario_id="synthetic-unit",
        issues=("missing_exam",),
        fields=RequestFields(doubts="Pergunta estrutural?"),
        relevant=(
            GoldTarget(
                "gm-ms-portaria-10341-2026-ratc",
                "Portaria GM/MS nº 10.341 > ANEXO I (RATC) > Art. 2º",
                "primary",
            ),
        ),
    )
    row.update(overrides)
    return RequestScenario(**row)


class CriteriaRegistryTests(unittest.TestCase):
    def test_v1_loads_and_has_eight_source_derived_criteria(self) -> None:
        registry = load_criteria_registry()
        self.assertEqual(registry.criteria_set_id, "criteria_v1")
        self.assertEqual(registry.chunking_config_id, "chunk_v1")
        self.assertEqual(len(registry.criteria), 8)
        ids = [row.criterion_id for row in registry.criteria]
        self.assertEqual(
            ids,
            [
                "request_information_model",
                "principal_question_clarity",
                "clinical_case_information",
                "focus_primary_secondary",
                "request_scope",
                "request_format",
                "telerregulation_evaluation",
                "teleconsultor_response_boundaries",
            ],
        )
        self.assertTrue(registry.universal_policy)
        self.assertNotIn("chunk_id", registry.path.read_text(encoding="utf-8"))

    def test_queries_are_deterministic_portuguese_probes(self) -> None:
        registry = load_criteria_registry()
        for row in registry.criteria:
            self.assertGreater(len(row.query), 40)
            self.assertIn(" ", row.query)
            self.assertNotIn("chunk_id", row.query)
            self.assertEqual(row.query, " ".join(row.query.split()))

    def test_rejects_chunk_id_lookup_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text(
                """
registry_version: 1
criteria_set_id: x
chunking_config_id: chunk_v1
criteria:
  - criterion_id: bad
    description: d
    source_justification: s
    query: dúvida principal relato
    chunk_id: abc:00:fff
    applicability:
      mode: always
      rules: [{type: always}]
""",
                encoding="utf-8",
            )
            with self.assertRaises(CriteriaError):
                load_criteria_registry(path)

    def test_no_scenario_ids_or_scenario_specific_text(self) -> None:
        blob = load_criteria_registry().path.read_text(encoding="utf-8")
        for leak in SCENARIO_LEAK_STRINGS:
            self.assertNotIn(leak, blob)


class ApplicabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = load_criteria_registry()

    def test_universal_construction_criteria_always_apply(self) -> None:
        signals = observe_request(
            RequestFields(
                doubts="Em adulto em acompanhamento na APS, com hipotese e exame ja descritos neste registro, qual ajuste de dose deve ser considerado agora?",
                casedescription="Relato preenchido.",
                clinicalexam="Exame preenchido.",
                diagnostichypothesis="Hipotese.",
                medicalprescription="Medicamento.",
            )
        )
        ids = {row.criterion_id for row in applicable_criteria(self.registry.criteria, signals)}
        self.assertIn("request_information_model", ids)
        self.assertIn("principal_question_clarity", ids)
        self.assertIn("clinical_case_information", ids)
        self.assertIn("teleconsultor_response_boundaries", ids)
        self.assertNotIn("focus_primary_secondary", ids)
        self.assertNotIn("request_format", ids)

    def test_empty_exam_is_structural_not_medical_necessity(self) -> None:
        signals = observe_request(
            RequestFields(doubts="Pergunta?", clinicalexam="", casedescription="caso")
        )
        self.assertIn("clinicalexam", signals.empty_fields)
        clinical = self.registry.criterion("clinical_case_information")
        self.assertTrue(criterion_applies(clinical, signals))

    def test_no_clinical_inference_from_field_wording(self) -> None:
        base = dict(
            doubts="Pergunta única de tamanho médio sobre um caso na APS?",
            casedescription="Relato clinico preenchido com contexto suficiente.",
            clinicalexam="Exame descrito.",
            diagnostichypothesis="Hipotese A",
            medicalprescription="Tratamento A",
        )
        a = observe_request(RequestFields(**base))
        b = observe_request(
            RequestFields(
                **{
                    **base,
                    "diagnostichypothesis": "Hipotese B totalmente diferente",
                    "medicalprescription": "Outro medicamento sem relacao",
                    "casedescription": "Outro relato clinico igualmente preenchido.",
                    "clinicalexam": "Outro exame igualmente preenchido.",
                }
            )
        )
        ids_a = [row.criterion_id for row in applicable_criteria(self.registry.criteria, a)]
        ids_b = [row.criterion_id for row in applicable_criteria(self.registry.criteria, b)]
        self.assertEqual(ids_a, ids_b)

    def test_format_tokens_and_multiple_questions(self) -> None:
        fmt = observe_request(
            RequestFields(
                doubts="Esta duvida pode ser resolvida por teleconsultoria assíncrona?",
                casedescription="caso",
                clinicalexam="exame",
                diagnostichypothesis="h",
                medicalprescription="m",
            )
        )
        ids = {row.criterion_id for row in applicable_criteria(self.registry.criteria, fmt)}
        self.assertIn("request_format", ids)
        multi = observe_request(
            RequestFields(
                doubts="1) Primeira pergunta? 2) Segunda pergunta? 3) Terceira pergunta?",
                casedescription="caso",
                clinicalexam="exame",
                diagnostichypothesis="h",
                medicalprescription="m",
            )
        )
        ids_m = {row.criterion_id for row in applicable_criteria(self.registry.criteria, multi)}
        self.assertIn("focus_primary_secondary", ids_m)


class EvidenceAndBudgetTests(unittest.TestCase):
    def test_dedup_preserves_multiple_origins(self) -> None:
        chunk = _chunk()
        a = evidence_from_hit(_hit(chunk, 2, 0.4), origin=ORIGIN_REQUEST)
        b = evidence_from_hit(
            _hit(chunk, 1, 0.9), origin=criterion_origin("request_information_model")
        )
        merged = merge_evidence(a, b)
        self.assertEqual(merged.chunk_id, chunk.chunk_id)
        self.assertEqual(
            merged.origins,
            (ORIGIN_REQUEST, criterion_origin("request_information_model")),
        )
        self.assertEqual(len(merged.lexical), 2)

    def test_universal_policy_provenance(self) -> None:
        chunk = _chunk()
        items = load_universal_policy_items(
            (chunk,),
            load_criteria_registry().universal_policy,
        )
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].origins, (ORIGIN_POLICY,))
        self.assertEqual(items[0].section_path, chunk.section_path)

    def test_budget_skips_whole_chunks_and_keeps_core(self) -> None:
        core = evidence_from_chunk(
            _chunk(text="x" * 100, chunk_id="core"),
            origins=(ORIGIN_POLICY,),
        )
        other = evidence_from_chunk(
            _chunk(
                text="y" * 50,
                chunk_id="other",
                document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
                section_path="MONTAGEM DA SOLICITAÇÃO > 2.4 Formato",
            ),
            origins=(ORIGIN_REQUEST,),
        )
        huge = evidence_from_chunk(
            _chunk(
                text="z" * 80,
                chunk_id="huge",
                document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
                section_path="MONTAGEM DA SOLICITAÇÃO > 2.2 Foco Principal e Focos Secundários",
            ),
            origins=(criterion_origin("focus_primary_secondary"),),
        )
        kept, evicted = apply_budget(
            (core, huge, other),
            max_chars=160,
            core_keys=frozenset(
                {(core.document_id, core.section_path)}
            ),
        )
        self.assertEqual([item.chunk_id for item in kept], ["core", "other"])
        self.assertEqual([item.chunk_id for item in evicted], ["huge"])
        self.assertTrue(all(item.char_count == len(item.text) for item in kept))

    def test_budget_does_not_truncate_core_mid_chunk(self) -> None:
        core = evidence_from_chunk(
            _chunk(text="n" * 200, chunk_id="core-legal"),
            origins=(ORIGIN_POLICY,),
        )
        kept, evicted = apply_budget((core,), max_chars=50, core_keys=frozenset())
        self.assertEqual(kept[0].text, core.text)
        self.assertEqual(len(kept[0].text), 200)
        self.assertEqual(evicted, ())


class AssemblyAndMetricsTests(unittest.TestCase):
    def test_runtime_retrieves_instead_of_mapping_criterion_to_expected_section(self) -> None:
        registry = load_criteria_registry()
        expected = registry.criterion("request_information_model").expected_sections[0]
        mapped = _chunk(
            chunk_id="mapped",
            document_id=expected.document_id,
            section_path=expected.section_path,
            text="modelo de informação dúvida principal relato",
        )
        other = _chunk(
            chunk_id="retrieved",
            document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
            section="2.4 Formato",
            section_path="MONTAGEM DA SOLICITAÇÃO > 2.4 Formato",
            text="formato síncrona assíncrona montagem da solicitação",
            guidance_role="complementary",
        )
        index = build_lexical_index((mapped, other))
        fields = RequestFields(doubts="formato síncrona ou assíncrona?")
        # Force Track B only for format by using a tiny fake registry query via retrieve
        result = assemble_evidence(
            fields,
            index=index,
            chunks=(mapped, other),
            registry=registry,
            variant="B",
            max_evidence_chars=5000,
        )
        ids = {item.chunk_id for item in result.before_budget}
        self.assertIn("retrieved", ids)

    def test_deterministic_assembly_and_variant_c_policy(self) -> None:
        art2 = _chunk(text="dúvida principal relato do caso sinais histórico exames tratamentos evolução")
        fmt = _chunk(
            chunk_id="fmt:00:bbb",
            document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
            section="2.4 Formato",
            section_path="MONTAGEM DA SOLICITAÇÃO > 2.4 Formato",
            text="formato da solicitação síncrona ou assíncrona",
            guidance_role="complementary",
        )
        index = build_lexical_index((art2, fmt))
        fields = RequestFields(doubts="Pergunta clara e específica sobre um caso?", casedescription="relato")
        registry = load_criteria_registry()
        first = assemble_evidence(
            fields, index=index, chunks=(art2, fmt), registry=registry, variant="C"
        )
        second = assemble_evidence(
            fields, index=index, chunks=(art2, fmt), registry=registry, variant="C"
        )
        self.assertEqual(
            [item.chunk_id for item in first.after_budget],
            [item.chunk_id for item in second.after_budget],
        )
        self.assertEqual(
            [item.origins for item in first.after_budget],
            [item.origins for item in second.after_budget],
        )
        policy_items = [item for item in first.before_budget if ORIGIN_POLICY in item.origins]
        self.assertTrue(policy_items)
        self.assertEqual(policy_items[0].chunk_id, art2.chunk_id)

    def test_full_evidence_set_coverage_and_complete_scenario_rate(self) -> None:
        scenario = _scenario(
            relevant=(
                GoldTarget("doc-a", "Art. 2º", "primary"),
                GoldTarget("doc-b", "2.2", "primary"),
            )
        )
        items = (
            evidence_from_chunk(
                _chunk(chunk_id="a", document_id="doc-a", section_path="Art. 2º"),
                origins=(ORIGIN_REQUEST,),
            ),
        )
        cov = score_evidence_set(scenario, items)
        self.assertAlmostEqual(cov.coverage, 0.5)
        self.assertFalse(cov.complete)
        complete = score_evidence_set(
            scenario,
            items
            + (
                evidence_from_chunk(
                    _chunk(chunk_id="b", document_id="doc-b", section_path="2.2"),
                    origins=(criterion_origin("focus_primary_secondary"),),
                ),
            ),
        )
        self.assertTrue(complete.complete)
        agg = aggregate_assembly(
            (cov, complete),
            total_primary_labels=4,
            total_primary_present=3,
        )
        self.assertAlmostEqual(agg["full_evidence_set_coverage"], 0.75)
        self.assertAlmostEqual(agg["complete_scenario_rate"], 0.5)

    def test_budget_eviction_failure_tag(self) -> None:
        scenario = _scenario()
        before = (
            evidence_from_chunk(
                _chunk(),
                origins=(ORIGIN_REQUEST,),
            ),
        )
        reason = classify_missing_primary(
            scenario=scenario,
            document_id="gm-ms-portaria-10341-2026-ratc",
            section_path="Portaria GM/MS nº 10.341 > ANEXO I (RATC) > Art. 2º",
            applicable_ids=("request_information_model",),
            before_budget=before,
            after_budget=(),
            registry=load_criteria_registry(),
        )
        self.assertEqual(reason, "budget eviction")

    def test_no_network(self) -> None:
        def _blocked(*_a, **_k):
            raise AssertionError("network access is not allowed")

        with patch("socket.socket", _blocked):
            registry = load_criteria_registry()
            signals = observe_request(RequestFields(doubts="Pergunta?"))
            applicable_criteria(registry.criteria, signals)
            art2 = _chunk()
            index = build_lexical_index((art2,))
            assemble_evidence(
                RequestFields(doubts="Pergunta?"),
                index=index,
                chunks=(art2,),
                registry=registry,
                variant="A",
            )


class IsolatedProbeValidationTests(unittest.TestCase):
    def test_probes_retrieve_expected_sections_when_corpus_present(self) -> None:
        from rag.chunk.persist import load_parsed_chunks
        from rag.index.build import CORPUS_IDS
        from rag.retrieve.lexical import lexical_retrieve
        from rag.retrieve.types import RetrieveConfig

        root = Path(__file__).resolve().parent.parent
        chunks = load_parsed_chunks(repo_root=root, document_ids=CORPUS_IDS)
        if not chunks:
            self.skipTest("chunk JSONL not acquired locally")
        registry = load_criteria_registry()
        index = build_lexical_index(chunks)
        for criterion in registry.criteria:
            hits = lexical_retrieve(
                criterion.query, index, config=RetrieveConfig(top_k=registry.track_b_top_k)
            )
            retrieved = {(h.document_id, h.section_path) for h in hits}
            expected = {(s.document_id, s.section_path) for s in criterion.expected_sections}
            self.assertTrue(
                retrieved & expected,
                msg=f"{criterion.criterion_id} did not retrieve any expected section",
            )


if __name__ == "__main__":
    unittest.main()
