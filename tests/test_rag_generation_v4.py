"""assist_grounded_v4: constrained schema, false sufficiency, frozen v1–v3."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from rag.eval.generation_gold import AcquisitionMiss, ExpectedAssertion
from rag.eval.generation_metrics import false_sufficiency
from rag.eval.request_query import RequestFields
from rag.generation.citations import assign_citations, citation_map_from_public
from rag.generation.json_schema import COMPACT_ISSUES_JSON_SCHEMA, openai_json_schema_response_format
from rag.generation.parse import PARSE_VALID
from rag.generation.preflight import SAFETY_MARGIN_TOKENS
from rag.generation.prompt import (
    PROMPT_VERSION,
    PROMPT_VERSION_V2,
    PROMPT_VERSION_V3,
    PROMPT_VERSION_V4,
    SYSTEM_PROMPT_V3,
    SYSTEM_PROMPT_V4,
    build_messages,
)
from rag.generation.schemas import (
    CONSTRAINED_JSON_OBJECT,
    CONSTRAINED_JSON_SCHEMA,
    CONTEXT_TOKEN_BUDGET_V1,
    DEFAULT_GENERATION_CONFIG_PATH,
    SCHEMA_COMPACT_ISSUES_V3,
    load_generation_config,
)
from rag.generation.serialize import SERIALIZATION_V3_COMPACT
from rag.generation.validation import validate_parsed_output
from tests.test_rag_grounded_generation import _context


def _citations(*paths: str):
    rows = []
    for i, path in enumerate(paths, start=1):
        rows.append(
            {
                "citation_id": f"E{i}",
                "group": "assessment",
                "section_path": path,
                "section": path.split(" > ")[-1],
            }
        )
    return citation_map_from_public(rows)


FOCO_PARENT = "Portaria > 2.2 Foco Principal e Focos Secundários"
FOCO_LEAF = "Portaria > 2.2 Foco Principal e Focos Secundários > 2.2.1 Escopo"
ART2 = "Portaria GM/MS nº 10.341 > ANEXO I (RATC) > Art. 2º"
FOCO_MISS = AcquisitionMiss(
    concept="foco",
    section_hint="2.2 Foco Principal e Focos Secundários",
    notes="",
)
MOTIV_MISS = AcquisitionMiss(concept="motivacao", section_hint="2.1 Motivação", notes="")


class V4ConfigAndConstraintTests(unittest.TestCase):
    def test_v4_config_frozen_contract(self) -> None:
        cfg = load_generation_config(DEFAULT_GENERATION_CONFIG_PATH.with_name("config_v4.yaml"))
        v3_token = load_generation_config(
            DEFAULT_GENERATION_CONFIG_PATH.with_name("config_v3_token_budget.yaml")
        )
        self.assertEqual(cfg.prompt_version, PROMPT_VERSION_V4)
        self.assertEqual(cfg.schema_id, SCHEMA_COMPACT_ISSUES_V3)
        self.assertEqual(cfg.context_selection_mode, CONTEXT_TOKEN_BUDGET_V1)
        self.assertEqual(cfg.safety_margin_tokens, 64)
        self.assertEqual(cfg.evidence_serialization, SERIALIZATION_V3_COMPACT)
        self.assertEqual(cfg.generation_policy_mode, "full")
        self.assertEqual(cfg.decoding.max_tokens, 384)
        self.assertEqual(cfg.reserved_output_tokens, 384)
        self.assertEqual(cfg.decoding.temperature, 0.0)
        self.assertEqual(cfg.decoding.seed, 1)
        self.assertFalse(cfg.decoding.force_json_object)
        self.assertEqual(cfg.decoding.constrained_decoding, CONSTRAINED_JSON_SCHEMA)
        self.assertEqual(cfg.context_selection_mode, v3_token.context_selection_mode)
        self.assertEqual(cfg.safety_margin_tokens, v3_token.safety_margin_tokens)
        self.assertEqual(cfg.evidence_serialization, v3_token.evidence_serialization)
        self.assertEqual(cfg.generation_policy_mode, v3_token.generation_policy_mode)
        yaml_blob = cfg.path.read_text(encoding="utf-8")
        self.assertNotIn("req-", yaml_blob)
        self.assertNotIn("scenario_id", yaml_blob)

    def test_json_schema_response_format_is_strict_compact(self) -> None:
        payload = openai_json_schema_response_format()
        self.assertEqual(payload["type"], "json_schema")
        self.assertTrue(payload["json_schema"]["strict"])
        schema = payload["json_schema"]["schema"]
        self.assertEqual(schema, COMPACT_ISSUES_JSON_SCHEMA)
        self.assertEqual(
            set(schema["required"]), {"assessment", "issues", "limitations"}
        )
        self.assertFalse(schema["additionalProperties"])
        issue = schema["properties"]["issues"]["items"]
        self.assertGreaterEqual(issue["properties"]["evidence_ids"]["minItems"], 1)

    def test_client_sends_json_schema_not_json_object(self) -> None:
        from rag.generation.client import chat_completion

        cfg = load_generation_config(DEFAULT_GENERATION_CONFIG_PATH.with_name("config_v4.yaml"))
        captured: dict = {}

        class _Resp:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {"choices": [{"message": {"content": '{"assessment":"sufficient","issues":[],"limitations":[]}'}}]}

        def fake_post(url, json=None, timeout=None):
            captured["url"] = url
            captured["json"] = json
            return _Resp()

        with patch("rag.generation.client.requests.post", fake_post):
            chat_completion(
                messages=[{"role": "user", "content": "x"}],
                decoding=cfg.decoding,
                llama_url="http://127.0.0.1:8084/completion",
            )
        rf = captured["json"]["response_format"]
        self.assertEqual(rf["type"], "json_schema")
        self.assertNotEqual(rf.get("type"), "json_object")
        self.assertIn("/v1/chat/completions", captured["url"])

    def test_v3_still_uses_json_object(self) -> None:
        from rag.generation.client import chat_completion

        cfg = load_generation_config(
            DEFAULT_GENERATION_CONFIG_PATH.with_name("config_v3_token_budget.yaml")
        )
        self.assertEqual(cfg.decoding.constrained_decoding, CONSTRAINED_JSON_OBJECT)
        self.assertTrue(cfg.decoding.force_json_object)
        captured: dict = {}

        class _Resp:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {"choices": [{"message": {"content": "{}"}}]}

        def fake_post(url, json=None, timeout=None):
            captured["json"] = json
            return _Resp()

        with patch("rag.generation.client.requests.post", fake_post):
            chat_completion(
                messages=[{"role": "user", "content": "x"}],
                decoding=cfg.decoding,
                llama_url="http://127.0.0.1:8084/completion",
            )
        self.assertEqual(captured["json"]["response_format"], {"type": "json_object"})


class V4ValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        _labeled, self.mapping = assign_citations(_context())

    def test_strict_schema_still_rejects_empty_limitation_and_unknown_field(self) -> None:
        obj = {
            "assessment": "needs_review",
            "issues": [
                {
                    "type": "missing",
                    "field": "clinicalexam",
                    "message": "Campo não informado.",
                    "evidence_ids": ["E1"],
                }
            ],
            "limitations": [""],
        }
        result = validate_parsed_output(
            obj,
            citations=self.mapping,
            parse_status=PARSE_VALID,
            schema_id=SCHEMA_COMPACT_ISSUES_V3,
            require_issue_evidence_ids=True,
            require_needs_review_issues=True,
        )
        self.assertFalse(result["strict_ok"])
        extra = {
            "assessment": "sufficient",
            "issues": [],
            "limitations": [],
            "diagnosis": "ok",
        }
        bad = validate_parsed_output(
            extra,
            citations=self.mapping,
            parse_status=PARSE_VALID,
            schema_id=SCHEMA_COMPACT_ISSUES_V3,
            require_issue_evidence_ids=True,
            require_needs_review_issues=True,
        )
        self.assertFalse(bad["ok"])
        self.assertTrue(any("unknown top-level" in e for e in bad["errors"]))

    def test_assessment_issues_consistency(self) -> None:
        sufficient_with_issue = {
            "assessment": "sufficient",
            "issues": [
                {
                    "type": "missing",
                    "field": "clinicalexam",
                    "message": "Campo não informado.",
                    "evidence_ids": ["E1"],
                }
            ],
            "limitations": [],
        }
        result = validate_parsed_output(
            sufficient_with_issue,
            citations=self.mapping,
            parse_status=PARSE_VALID,
            schema_id=SCHEMA_COMPACT_ISSUES_V3,
            require_issue_evidence_ids=True,
            require_needs_review_issues=True,
        )
        self.assertFalse(result["ok"])
        needs_empty = {"assessment": "needs_review", "issues": [], "limitations": []}
        v4 = validate_parsed_output(
            needs_empty,
            citations=self.mapping,
            parse_status=PARSE_VALID,
            schema_id=SCHEMA_COMPACT_ISSUES_V3,
            require_issue_evidence_ids=True,
            require_needs_review_issues=True,
        )
        self.assertFalse(v4["ok"])
        v3 = validate_parsed_output(
            needs_empty,
            citations=self.mapping,
            parse_status=PARSE_VALID,
            schema_id=SCHEMA_COMPACT_ISSUES_V3,
        )
        self.assertTrue(v3["strict_ok"])

    def test_g_ids_rejected_as_issue_evidence(self) -> None:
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
            obj,
            citations=self.mapping,
            parse_status=PARSE_VALID,
            schema_id=SCHEMA_COMPACT_ISSUES_V3,
            require_issue_evidence_ids=True,
            require_needs_review_issues=True,
        )
        self.assertFalse(result["ok"])
        self.assertTrue(any("generation-policy" in e for e in result["errors"]))

    def test_issue_without_e_id_fails_v4_not_v3_missing_type(self) -> None:
        obj = {
            "assessment": "needs_review",
            "issues": [
                {
                    "type": "missing",
                    "field": "clinicalexam",
                    "message": "Campo não informado.",
                    "evidence_ids": [],
                }
            ],
            "limitations": [],
        }
        v4 = validate_parsed_output(
            obj,
            citations=self.mapping,
            parse_status=PARSE_VALID,
            schema_id=SCHEMA_COMPACT_ISSUES_V3,
            require_issue_evidence_ids=True,
            require_needs_review_issues=True,
        )
        self.assertFalse(v4["ok"])
        v3 = validate_parsed_output(
            obj,
            citations=self.mapping,
            parse_status=PARSE_VALID,
            schema_id=SCHEMA_COMPACT_ISSUES_V3,
        )
        self.assertTrue(v3["strict_ok"])


class FalseSufficiencyTests(unittest.TestCase):
    def test_evolution_sufficient_empty_is_false_sufficiency(self) -> None:
        parsed = {"assessment": "sufficient", "issues": [], "limitations": []}
        fs = false_sufficiency(
            parsed,
            fields=RequestFields(casedescription="sem evolução clínica"),
            expected=(ExpectedAssertion(type="missing_evolution_in_case"),),
            citations=_citations(ART2),
            misses=(),
        )
        self.assertTrue(fs["is_false_sufficiency"])
        self.assertEqual(fs["omitted"], ["missing_evolution_in_case"])

    def test_control_sufficient_is_not_false_sufficiency(self) -> None:
        parsed = {"assessment": "sufficient", "issues": [], "limitations": []}
        fs = false_sufficiency(
            parsed,
            fields=RequestFields(doubts="Dose de losartana?"),
            expected=(ExpectedAssertion(type="specific_principal_question"),),
            citations=_citations(ART2),
            misses=(),
        )
        self.assertFalse(fs["is_false_sufficiency"])
        self.assertEqual(fs["omitted"], [])

    def test_overly_broad_excluded_when_foco_parent_not_packed(self) -> None:
        parsed = {"assessment": "sufficient", "issues": [], "limitations": []}
        fs = false_sufficiency(
            parsed,
            fields=RequestFields(clinicalexam=""),
            expected=(
                ExpectedAssertion(type="overly_broad_question"),
                ExpectedAssertion(type="observed_absence", field="clinicalexam"),
            ),
            citations=_citations(FOCO_LEAF, ART2),
            misses=(FOCO_MISS,),
        )
        self.assertTrue(fs["is_false_sufficiency"])
        self.assertEqual(fs["omitted"], ["observed_absence:clinicalexam"])

    def test_overly_broad_counts_when_foco_parent_packed(self) -> None:
        parsed = {"assessment": "sufficient", "issues": [], "limitations": []}
        fs = false_sufficiency(
            parsed,
            fields=RequestFields(),
            expected=(ExpectedAssertion(type="overly_broad_question"),),
            citations=_citations(FOCO_PARENT),
            misses=(FOCO_MISS,),
        )
        self.assertTrue(fs["is_false_sufficiency"])
        self.assertIn("overly_broad_question", fs["omitted"])

    def test_motivacao_miss_does_not_exclude_empty_fields(self) -> None:
        parsed = {"assessment": "sufficient", "issues": [], "limitations": []}
        fs = false_sufficiency(
            parsed,
            fields=RequestFields(),
            expected=(ExpectedAssertion(type="observed_absence", field="clinicalexam"),),
            citations=_citations(ART2),
            misses=(MOTIV_MISS,),
        )
        self.assertTrue(fs["is_false_sufficiency"])

    def test_needs_review_is_not_false_sufficiency(self) -> None:
        parsed = {
            "assessment": "needs_review",
            "issues": [
                {
                    "type": "missing",
                    "field": "clinicalexam",
                    "message": "Exame clínico não informado.",
                    "evidence_ids": ["E1"],
                }
            ],
            "limitations": [],
        }
        fs = false_sufficiency(
            parsed,
            fields=RequestFields(),
            expected=(ExpectedAssertion(type="observed_absence", field="clinicalexam"),),
            citations=_citations(ART2),
            misses=(),
        )
        self.assertFalse(fs["is_false_sufficiency"])


class FrozenPromptAndContextTests(unittest.TestCase):
    def test_v1_v2_v3_prompts_and_configs_frozen(self) -> None:
        v1 = load_generation_config()
        v2 = load_generation_config(DEFAULT_GENERATION_CONFIG_PATH.with_name("config_v2.yaml"))
        v3 = load_generation_config(DEFAULT_GENERATION_CONFIG_PATH.with_name("config_v3.yaml"))
        v3_token = load_generation_config(
            DEFAULT_GENERATION_CONFIG_PATH.with_name("config_v3_token_budget.yaml")
        )
        self.assertEqual(v1.prompt_version, PROMPT_VERSION)
        self.assertEqual(v2.prompt_version, PROMPT_VERSION_V2)
        self.assertEqual(v3.prompt_version, PROMPT_VERSION_V3)
        self.assertEqual(v3_token.prompt_version, PROMPT_VERSION_V3)
        self.assertEqual(v3.decoding.max_tokens, 384)
        self.assertTrue(v3.decoding.force_json_object)
        self.assertIn("issues=[] é válido", SYSTEM_PROMPT_V3)
        self.assertIn("```json", SYSTEM_PROMPT_V3)
        self.assertLess(len(SYSTEM_PROMPT_V4), len(SYSTEM_PROMPT_V3))
        self.assertNotIn("well_supported_elements", SYSTEM_PROMPT_V4)
        self.assertNotIn("req-", SYSTEM_PROMPT_V4)

    def test_v4_prompt_uses_compact_units_no_gold(self) -> None:
        cfg = load_generation_config(DEFAULT_GENERATION_CONFIG_PATH.with_name("config_v4.yaml"))
        labeled, mapping = assign_citations(_context())
        messages = build_messages(
            RequestFields(doubts="Pergunta objetiva?", casedescription="Relato."),
            labeled_units=labeled,
            citations=mapping,
            config=cfg,
        )
        blob = messages[0]["content"] + messages[1]["content"]
        self.assertEqual(messages[0]["content"], SYSTEM_PROMPT_V4)
        self.assertNotIn("req-", blob)
        self.assertNotIn("generation_gold", blob)
        self.assertIn("[E1]", blob)
        self.assertIn("Evidências de avaliação da solicitação:", blob)
        self.assertNotIn("well_supported_elements", blob)

    def test_v4_packing_budget_uses_frozen_v3_instruction_envelope(self) -> None:
        from rag.generation.preflight import preflight_budget
        from rag.packing.tokens import TokenCounter
        from rag.packing.units import whole_chunk_unit
        from tests.test_rag_grounded_generation import _chunk, _item
        from rag.retrieval.evidence import ORIGIN_POLICY

        counter = TokenCounter(lambda text: type("E", (), {"ids": list(text)})())
        policy = (
            whole_chunk_unit(_item(_chunk(section="Art. 3º", text="Art. 3º."), (ORIGIN_POLICY,))),
        )
        fields = RequestFields(doubts="Pergunta objetiva?")
        v3 = load_generation_config(
            DEFAULT_GENERATION_CONFIG_PATH.with_name("config_v3_token_budget.yaml")
        )
        v4 = load_generation_config(DEFAULT_GENERATION_CONFIG_PATH.with_name("config_v4.yaml"))
        from dataclasses import replace as dc_replace

        v3_pre = preflight_budget(fields, generation_policy=policy, config=v3, counter=counter)
        v4_budget_cfg = dc_replace(v4, prompt_version="assist_grounded_v3")
        v4_measured = preflight_budget(
            fields, generation_policy=policy, config=v4_budget_cfg, counter=counter
        )
        self.assertEqual(
            v3_pre["available_assessment_tokens"],
            v4_measured["available_assessment_tokens"],
        )
        v4_native = preflight_budget(fields, generation_policy=policy, config=v4, counter=counter)
        self.assertGreater(
            v4_native["available_assessment_tokens"],
            v3_pre["available_assessment_tokens"],
        )

    def test_token_aware_selector_unchanged(self) -> None:
        from rag.packing.select import TOKEN_BUDGET_V1

        self.assertEqual(TOKEN_BUDGET_V1, "token_budget_v1")
        self.assertEqual(SAFETY_MARGIN_TOKENS, 64)
        select_src = (
            Path(__file__).resolve().parent.parent / "rag" / "packing" / "select.py"
        ).read_text(encoding="utf-8")
        self.assertIn("def select_assessment_context_tokens", select_src)

    def test_runtime_has_no_gold_access(self) -> None:
        gen_dir = Path(__file__).resolve().parent.parent / "rag" / "generation"
        for name in ("json_schema.py", "config_v4.yaml", "prompt.py", "client.py"):
            blob = (gen_dir / name).read_text(encoding="utf-8")
            self.assertNotIn("generation_gold", blob)
            self.assertNotIn("req-missing-evolution", blob)


if __name__ == "__main__":
    unittest.main()
