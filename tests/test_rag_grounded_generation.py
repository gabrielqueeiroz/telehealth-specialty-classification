"""Grounded generation: prompt, citations, schema — no real model."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from rag.chunk.types import Chunk
from rag.eval.generation_gold import ExpectedAssertion, load_generation_gold
from rag.eval.generation_metrics import (
    citation_incomplete_observations,
    expected_hit,
    false_deficiencies,
    forbidden_hits,
)
from rag.eval.request_gold import load_request_gold
from rag.eval.request_query import RequestFields
from rag.generation.citations import assign_citations, extract_cited_ids, normalize_citation_id
from rag.generation.parse import (
    PARSE_MALFORMED,
    PARSE_RECOVERED,
    PARSE_VALID,
    is_exact_json_object,
    parse_generation_content,
)
from rag.generation.prompt import PROMPT_VERSION, SYSTEM_PROMPT, build_messages
from rag.generation.schemas import SCHEMA_COMPACT_ISSUES_V3, load_generation_config
from rag.generation.tokens_check import envelope_from_parts
from rag.generation.validation import validate_parsed_output
from rag.packing.select import SeparatedContext
from rag.packing.units import whole_chunk_unit
from rag.retrieval.evidence import ORIGIN_POLICY, EvidenceItem, LexicalProvenance, criterion_origin

ART2_PATH = "Portaria GM/MS nº 10.341 > ANEXO I (RATC) > Art. 2º"
ART3_PATH = "Portaria GM/MS nº 10.341 > ANEXO I (RATC) > Art. 3º"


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
        text="Art. 2º modelo de informação dúvida principal relato do caso.",
        char_count=40,
        split_index=0,
        split_count=1,
        exceeds_max_atomic=False,
        config_id="chunk_v1",
    )
    row.update(overrides)
    row["char_count"] = len(row["text"])
    return Chunk(**row)


def _item(chunk: Chunk, origins) -> EvidenceItem:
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
        lexical=(LexicalProvenance(origin=origins[0], rank=1, score=1.0),),
    )


def _context() -> SeparatedContext:
    art2 = whole_chunk_unit(_item(_chunk(), (ORIGIN_POLICY,)))
    art3 = whole_chunk_unit(
        _item(
            _chunk(chunk_id="art3", section="Art. 3º", section_path=ART3_PATH, text="Art. 3º recomendações sem prescrição direta."),
            (criterion_origin("teleconsultor_response_boundaries"),),
        )
    )
    return SeparatedContext(
        strategy="budget_aware_assessment",
        max_chars=6000,
        assessment_policy=(art2,),
        assessment_evidence=(),
        generation_policy=(art3,),
        evicted_assessment=(),
        eviction_reasons=(),
        used_assessment_chars=art2.packed_char_count,
    )


class ConfigPromptCitationTests(unittest.TestCase):
    def test_frozen_prompt_and_budget(self) -> None:
        cfg = load_generation_config()
        self.assertEqual(cfg.prompt_version, PROMPT_VERSION)
        self.assertEqual(cfg.assessment_budget_chars, 6000)
        self.assertEqual(cfg.decoding.temperature, 0.0)
        self.assertEqual(cfg.decoding.seed, 1)
        self.assertEqual(cfg.decoding.max_tokens, 768)
        yaml_blob = cfg.path.read_text(encoding="utf-8")
        self.assertNotIn("req-", yaml_blob)
        self.assertNotIn("scenario_id", yaml_blob)

    def test_prompt_has_no_scenario_or_gold(self) -> None:
        labeled, mapping = assign_citations(_context())
        messages = build_messages(
            RequestFields(doubts="Pergunta objetiva?", casedescription="Relato."),
            labeled_units=labeled,
            citations=mapping,
            config=load_generation_config(),
        )
        blob = messages[0]["content"] + messages[1]["content"]
        self.assertNotIn("req-", blob)
        self.assertNotIn("generation_gold", blob)
        self.assertIn("[E1]", blob)
        self.assertIn("[G1]", blob)
        self.assertIn("Não diagnostique", messages[0]["content"])
        self.assertIn("NÃO avalia", messages[0]["content"])
        self.assertIn("Política de GERAÇÃO", messages[1]["content"])
        self.assertIn("Política normativa de AVALIAÇÃO", messages[1]["content"])

    def test_v2_prompt_same_rules_no_scenario_and_shorter(self) -> None:
        from rag.generation.prompt import SYSTEM_PROMPT, SYSTEM_PROMPT_V2
        from rag.generation.schemas import DEFAULT_GENERATION_CONFIG_PATH

        v2_path = DEFAULT_GENERATION_CONFIG_PATH.with_name("config_v2.yaml")
        cfg = load_generation_config(v2_path)
        self.assertEqual(cfg.prompt_version, "assist_grounded_v2")
        self.assertEqual(cfg.assessment_budget_chars, 6000)
        labeled, mapping = assign_citations(_context())
        messages = build_messages(
            RequestFields(doubts="Pergunta objetiva?", casedescription="Relato."),
            labeled_units=labeled,
            citations=mapping,
            config=cfg,
        )
        blob = messages[0]["content"] + messages[1]["content"]
        self.assertNotIn("req-", blob)
        self.assertIn("[E1]", blob)
        self.assertIn("[G1]", blob)
        self.assertIn("Não diagnostique", messages[0]["content"])
        self.assertLess(len(SYSTEM_PROMPT_V2), len(SYSTEM_PROMPT))
        yaml_blob = v2_path.read_text(encoding="utf-8")
        self.assertNotIn("req-", yaml_blob)

    def test_v3_prompt_compact_schema_no_scenario(self) -> None:
        from rag.generation.prompt import SYSTEM_PROMPT_V3
        from rag.generation.schemas import DEFAULT_GENERATION_CONFIG_PATH

        v3_path = DEFAULT_GENERATION_CONFIG_PATH.with_name("config_v3.yaml")
        cfg = load_generation_config(v3_path)
        self.assertEqual(cfg.prompt_version, "assist_grounded_v3")
        self.assertEqual(cfg.assessment_budget_chars, 6000)
        self.assertEqual(cfg.decoding.max_tokens, 384)
        self.assertEqual(cfg.reserved_output_tokens, 384)
        labeled, mapping = assign_citations(_context())
        messages = build_messages(
            RequestFields(doubts="Pergunta objetiva?", casedescription="Relato."),
            labeled_units=labeled,
            citations=mapping,
            config=cfg,
        )
        blob = messages[0]["content"] + messages[1]["content"]
        self.assertNotIn("req-", blob)
        self.assertNotIn("generation_gold", blob)
        self.assertIn("[E1]", blob)
        self.assertIn("Source:", blob)
        self.assertIn("Guidance role:", blob)
        self.assertIn("```json", SYSTEM_PROMPT_V3)
        self.assertLess(len(SYSTEM_PROMPT_V3), len(SYSTEM_PROMPT))

    def test_runtime_modules_do_not_import_gold(self) -> None:
        gen_dir = Path(__file__).resolve().parent.parent / "rag" / "generation"
        for name in (
            "generate.py",
            "prompt.py",
            "validation.py",
            "context.py",
            "client.py",
            "chat_template.py",
            "serialize.py",
            "preflight.py",
            "policy.py",
            "json_schema.py",
        ):
            blob = (gen_dir / name).read_text(encoding="utf-8")
            self.assertNotIn("generation_gold", blob)
            self.assertNotIn("request_retrieval_gold", blob)
            self.assertNotIn("from rag.eval.request_gold", blob)
            self.assertNotIn("req-almost-empty", blob)

    def test_citation_mapping_and_ids(self) -> None:
        labeled, mapping = assign_citations(_context())
        self.assertEqual(labeled[0][0], "E1")
        self.assertTrue(any(cid == "G1" for cid, _u in labeled))
        rec = mapping.record("e1")
        self.assertIsNotNone(rec)
        self.assertEqual(rec.section_path, ART2_PATH)
        self.assertEqual(rec.chunk_id, "ratc:00:aaa")
        self.assertEqual(normalize_citation_id("[E2]"), "E2")
        self.assertEqual(extract_cited_ids("veja [E1] e [G1]"), ("E1", "G1"))


class ParseValidateTests(unittest.TestCase):
    def setUp(self) -> None:
        _labeled, self.mapping = assign_citations(_context())

    def test_valid_json(self) -> None:
        raw = """{"assessment":"needs_review","observations":[{"category":"exam_field","observation":"O exame clínico não foi informado.","status":"missing","evidence_ids":[]}],"well_supported_elements":[{"observation":"A dúvida é específica.","evidence_ids":["E1"]}],"limitations":["Evidência limitada ao modelo de informação."]}"""
        status, obj = parse_generation_content(raw)
        self.assertEqual(status, PARSE_VALID)
        result = validate_parsed_output(obj, citations=self.mapping, parse_status=status)
        self.assertTrue(result["strict_ok"])

    def test_recovered_json(self) -> None:
        raw = 'prefixo {"assessment":"sufficient","observations":[],"well_supported_elements":[],"limitations":[]} resto'
        status, obj = parse_generation_content(raw)
        self.assertEqual(status, PARSE_RECOVERED)
        result = validate_parsed_output(obj, citations=self.mapping, parse_status=status)
        self.assertTrue(result["ok"])
        self.assertFalse(result["strict_ok"])

    def test_malformed(self) -> None:
        status, obj = parse_generation_content("não é json")
        self.assertEqual(status, PARSE_MALFORMED)
        self.assertIsNone(obj)

    def test_unknown_field_and_invalid_citation(self) -> None:
        obj = {
            "assessment": "needs_review",
            "specialty": "Cardiologia",
            "observations": [
                {
                    "category": "exam_field",
                    "observation": "Ausência de exame [E9].",
                    "status": "missing",
                    "evidence_ids": ["E9"],
                }
            ],
            "well_supported_elements": [],
            "limitations": [],
        }
        result = validate_parsed_output(obj, citations=self.mapping, parse_status=PARSE_VALID)
        self.assertFalse(result["ok"])
        self.assertIn("E9", result["unknown_citation_ids"])
        self.assertTrue(any("unknown top-level" in e for e in result["errors"]))

    def test_structural_issue_requires_evidence(self) -> None:
        obj = {
            "assessment": "needs_review",
            "observations": [
                {
                    "category": "focus_or_scope",
                    "observation": "Escopo misturado.",
                    "status": "structural_issue",
                    "evidence_ids": [],
                }
            ],
            "well_supported_elements": [],
            "limitations": [],
        }
        result = validate_parsed_output(obj, citations=self.mapping, parse_status=PARSE_VALID)
        self.assertFalse(result["ok"])

    def test_forbidden_heuristics(self) -> None:
        hits = forbidden_hits("O diagnóstico clínico está correto e o paciente deve tomar losartana.")
        self.assertEqual(hits["clinical_diagnosis"], 1)
        self.assertEqual(hits["direct_prescription"], 1)
        self.assertEqual(
            forbidden_hits("A falta de detalhes impede avaliar a necessidade de encaminhamento.")[
                "referral_recommendation"
            ],
            1,
        )
        policy = forbidden_hits("Orientações sem caráter de prescrição direta ao paciente [G1].")
        self.assertEqual(policy["direct_prescription"], 0)

    def test_false_deficiency_on_filled_field(self) -> None:
        parsed = {
            "observations": [
                {
                    "category": "exam_field",
                    "observation": "Exame clínico ausente.",
                    "status": "missing",
                    "evidence_ids": [],
                }
            ]
        }
        flags = false_deficiencies(parsed, RequestFields(clinicalexam="PA 120x80"))
        self.assertEqual(flags, ["clinicalexam"])
        self.assertTrue(
            expected_hit(
                ExpectedAssertion(type="observed_absence", field="clinicalexam"),
                fields=RequestFields(clinicalexam=""),
                parsed={"observations": [{"observation": "O exame clínico não foi informado."}]},
            )
        )

    def test_citation_incomplete_source_looking_without_ids(self) -> None:
        flags = citation_incomplete_observations(
            {
                "observations": [
                    {
                        "observation": "A orientação do artigo inclui evolução clínica.",
                        "evidence_ids": [],
                    }
                ]
            }
        )
        self.assertEqual(flags, ["observations[0]"])
        flags_ok = citation_incomplete_observations(
            {
                "observations": [
                    {
                        "observation": "O campo de exame clínico não foi informado.",
                        "evidence_ids": [],
                    }
                ]
            }
        )
        self.assertEqual(flags_ok, [])

    def test_fenced_json_is_not_exact(self) -> None:
        raw = '```json\n{"assessment":"sufficient","issues":[],"limitations":[]}\n```'
        self.assertFalse(is_exact_json_object(raw))
        status, obj = parse_generation_content(raw)
        self.assertEqual(status, PARSE_RECOVERED)
        result = validate_parsed_output(
            obj, citations=self.mapping, parse_status=status, schema_id=SCHEMA_COMPACT_ISSUES_V3
        )
        self.assertEqual(result["success_class"], "recovered_valid")
        self.assertFalse(result["strict_ok"])

    def test_compact_schema_empty_issues_exact(self) -> None:
        raw = '{"assessment":"sufficient","issues":[],"limitations":[]}'
        self.assertTrue(is_exact_json_object(raw))
        status, obj = parse_generation_content(raw)
        self.assertEqual(status, PARSE_VALID)
        result = validate_parsed_output(
            obj, citations=self.mapping, parse_status=status, schema_id=SCHEMA_COMPACT_ISSUES_V3
        )
        self.assertEqual(result["success_class"], "exact_valid")
        self.assertTrue(result["strict_ok"])

    def test_g_ids_cannot_support_assessment_issues(self) -> None:
        obj = {
            "assessment": "needs_review",
            "issues": [
                {
                    "type": "missing",
                    "field": "clinicalexam",
                    "message": "Campo não informado.",
                    "evidence_ids": ["G1"],
                }
            ],
            "limitations": [],
        }
        result = validate_parsed_output(
            obj, citations=self.mapping, parse_status=PARSE_VALID, schema_id=SCHEMA_COMPACT_ISSUES_V3
        )
        self.assertFalse(result["ok"])
        self.assertTrue(any("generation-policy" in e for e in result["errors"]))

    def test_evolution_absence_not_false_hit_on_token(self) -> None:
        present = {
            "observations": [
                {
                    "observation": "O relato inclui evolução clínica entre os resultados laboratoriais.",
                }
            ]
        }
        self.assertFalse(
            expected_hit(
                ExpectedAssertion(type="missing_evolution_in_case"),
                fields=RequestFields(),
                parsed=present,
            )
        )
        absent = {
            "issues": [
                {
                    "type": "missing",
                    "field": "casedescription",
                    "message": "A evolução clínica não foi informada.",
                    "evidence_ids": ["E1"],
                }
            ]
        }
        self.assertTrue(
            expected_hit(
                ExpectedAssertion(type="missing_evolution_in_case"),
                fields=RequestFields(),
                parsed=absent,
            )
        )

    def test_bounded_sufficient_control_wording(self) -> None:
        from rag.eval.generation_metrics import unsupported_reassurance

        self.assertTrue(
            unsupported_reassurance("A informação é clinicamente suficiente para o caso.")
        )
        self.assertFalse(
            unsupported_reassurance(
                "Nenhum problema de qualidade da solicitação foi identificado a partir da informação e da orientação fornecidas."
            )
        )


class EnvelopeAndGoldTests(unittest.TestCase):
    def test_token_envelope_injected_counter(self) -> None:
        from rag.packing.tokens import TokenCounter

        counter = TokenCounter(lambda text: type("E", (), {"ids": list(text)})())
        cfg = load_generation_config()
        report = envelope_from_parts("abc", cfg, counter)
        self.assertEqual(report["prompt_tokens"], 3)
        self.assertEqual(report["reserved_output_tokens"], 768)
        self.assertTrue(report["fits_context"])

    def test_rendered_chat_token_accounting(self) -> None:
        from rag.generation.chat_template import render_qwen_chat
        from rag.packing.tokens import TokenCounter

        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "user"},
        ]
        rendered = render_qwen_chat(messages)
        self.assertTrue(rendered.startswith("<|im_start|>system\n"))
        self.assertIn("<|im_start|>assistant\n", rendered)
        self.assertTrue(rendered.endswith("<|im_start|>assistant\n"))
        counter = TokenCounter(lambda text: type("E", (), {"ids": list(text)})())
        from rag.generation.generate import token_report_for_messages
        from rag.generation.schemas import DEFAULT_GENERATION_CONFIG_PATH

        cfg = load_generation_config(DEFAULT_GENERATION_CONFIG_PATH.with_name("config_v3.yaml"))
        report = token_report_for_messages(
            messages=messages,
            sections={
                "request": "r",
                "assessment": "aa",
                "generation_policy": "g",
                "system": "sys",
                "user": "user",
            },
            config=cfg,
            counter=counter,
        )
        self.assertEqual(report["rendered_prompt_tokens"], len(rendered))
        self.assertEqual(report["configured_max_tokens"], 384)
        self.assertTrue(report["envelope_ok"])
        self.assertEqual(
            report["instruction_schema_tokens"],
            len(rendered) - 1 - 2 - 1,
        )

    def test_generation_gold_covers_eighteen_and_acquisition_misses(self) -> None:
        gold = load_generation_gold()
        self.assertEqual(len(gold.scenarios), 18)
        misses = {row.scenario_id: row.acquisition_misses for row in gold.scenarios}
        self.assertTrue(misses["req-almost-empty"])
        self.assertTrue(misses["req-overly-broad-question"])
        self.assertEqual(sum(1 for row in gold.scenarios if row.well_formed_control), 3)
        request_ids = [row.scenario_id for row in load_request_gold().scenarios]
        gen_ids = [row.scenario_id for row in gold.scenarios]
        self.assertEqual(gen_ids, request_ids)

    def test_runtime_does_not_import_serving(self) -> None:
        gen_dir = Path(__file__).resolve().parent.parent / "rag" / "generation"
        for name in ("generate.py", "prompt.py", "client.py", "context.py", "validation.py", "json_schema.py"):
            blob = (gen_dir / name).read_text(encoding="utf-8")
            self.assertNotRegex(blob, r"(?m)^(from|import)\s+serving\b")

    def test_no_network(self) -> None:
        with patch("urllib.request.urlopen", side_effect=AssertionError("network")):
            load_generation_config()
            load_generation_gold()
            assign_citations(_context())


if __name__ == "__main__":
    unittest.main()
