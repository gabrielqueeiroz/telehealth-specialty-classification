"""Token-aware assessment selection (injected tokenizer; no real model)."""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

from rag.eval.request_query import RequestFields
from rag.generation.citations import assign_citations, mapping_public
from rag.generation.policy import POLICY_ART3_ITEM_IV, select_generation_policy
from rag.generation.preflight import (
    SAFETY_MARGIN_TOKENS,
    available_assessment_tokens,
    envelope_holds,
    preflight_budget,
)
from rag.generation.prompt import build_messages
from rag.generation.schemas import (
    CONTEXT_TOKEN_BUDGET_V1,
    DEFAULT_GENERATION_CONFIG_PATH,
    load_generation_config,
)
from rag.generation.serialize import (
    SERIALIZATION_V3_COMPACT,
    SERIALIZATION_V3_FULL,
    COST_PLACEHOLDER_ID,
    document_short_id,
    make_unit_cost_fn,
    serialize_unit,
    unit_token_breakdown,
    unit_token_cost,
)
from rag.packing.select import TOKEN_BUDGET_V1, select_assessment_context_tokens
from rag.packing.select_schema import load_selection_config
from rag.packing.schema import load_packing_config
from rag.packing.tokens import TokenCounter
from rag.retrieval.schema import load_criteria_registry
from tests.test_rag_context_selection import (
    ART2_PATH,
    ART3_PATH,
    ART3_TEXT,
    FOCUS_PATH,
    SCOPE_PATH,
    _chunk,
    _item,
    _select,
)
from rag.packing.units import whole_chunk_unit
from rag.retrieval.evidence import ORIGIN_POLICY, criterion_origin


def _counter() -> TokenCounter:
    return TokenCounter(lambda text: type("E", (), {"ids": list(text)})())


class TokenBudgetContractTests(unittest.TestCase):
    def test_safety_margin_frozen(self) -> None:
        self.assertEqual(SAFETY_MARGIN_TOKENS, 64)

    def test_available_budget_formula(self) -> None:
        available = available_assessment_tokens(
            fixed_rendered_tokens=2000,
            context_tokens=4096,
            reserved_output_tokens=384,
            safety_margin_tokens=64,
        )
        self.assertEqual(available, 4096 - 2000 - 384 - 64)
        self.assertTrue(
            envelope_holds(
                rendered_prompt_tokens=2000,
                reserved_output_tokens=384,
                safety_margin_tokens=64,
                context_tokens=4096,
            )
        )
        self.assertFalse(
            envelope_holds(
                rendered_prompt_tokens=3700,
                reserved_output_tokens=384,
                safety_margin_tokens=64,
                context_tokens=4096,
            )
        )

    def test_preflight_deterministic_and_excludes_assessment(self) -> None:
        cfg = load_generation_config(DEFAULT_GENERATION_CONFIG_PATH.with_name("config_v3.yaml"))
        cfg = replace(
            cfg,
            context_selection_mode=CONTEXT_TOKEN_BUDGET_V1,
            safety_margin_tokens=SAFETY_MARGIN_TOKENS,
        )
        art3 = whole_chunk_unit(
            _item(
                _chunk(chunk_id="art3", section="Art. 3º", section_path=ART3_PATH, text=ART3_TEXT),
                (criterion_origin("teleconsultor_response_boundaries"),),
            )
        )
        fields = RequestFields(doubts="Pergunta objetiva?", casedescription="Relato.")
        first = preflight_budget(
            fields, generation_policy=(art3,), config=cfg, counter=_counter()
        )
        second = preflight_budget(
            fields, generation_policy=(art3,), config=cfg, counter=_counter()
        )
        self.assertEqual(first["fixed_rendered_tokens"], second["fixed_rendered_tokens"])
        self.assertEqual(first["available_assessment_tokens"], second["available_assessment_tokens"])
        self.assertIn("(nenhuma)", first["rendered_fixed_prompt"])
        self.assertNotIn("[E1]", first["rendered_fixed_prompt"])
        self.assertIn("[G1]", first["rendered_fixed_prompt"])
        self.assertIn(ART3_TEXT.split("\n")[0][:20], first["rendered_fixed_prompt"])

    def test_rendered_unit_cost_includes_metadata(self) -> None:
        unit = whole_chunk_unit(_item(_chunk(), (ORIGIN_POLICY,)))
        counter = _counter()
        rendered = serialize_unit("E1", unit, SERIALIZATION_V3_FULL)
        self.assertIn("Source:", rendered)
        self.assertIn("Guidance role:", rendered)
        self.assertTrue(rendered.endswith(unit.packed_text))
        cost = unit_token_cost(unit, counter=counter, serialization=SERIALIZATION_V3_FULL, citation_id="E1")
        self.assertEqual(cost, len(rendered + "\n\n"))
        row = unit_token_breakdown(
            unit, counter=counter, serialization=SERIALIZATION_V3_FULL, citation_id="E1"
        )
        self.assertEqual(row["raw_text_tokens"], len(unit.packed_text))
        self.assertGreater(row["metadata_tokens"], 0)
        self.assertEqual(row["rendered_unit_tokens"], len(rendered))
        self.assertGreater(row["rendered_unit_tokens"], row["raw_text_tokens"])

    def test_compact_serialization_keeps_text_and_external_provenance(self) -> None:
        from rag.packing.select import SeparatedContext

        art2 = whole_chunk_unit(
            _item(_chunk(), (ORIGIN_POLICY,)),
            source_url="https://example.invalid/ratc",
        )
        compact = serialize_unit("E1", art2, SERIALIZATION_V3_COMPACT)
        self.assertIn(f"[E1] {document_short_id(art2.document_id)} | {art2.section}", compact)
        self.assertIn(art2.packed_text, compact)
        self.assertNotIn("https://example.invalid/ratc", compact)
        self.assertNotIn("Guidance role:", compact)
        ctx = SeparatedContext(
            strategy=TOKEN_BUDGET_V1,
            max_chars=0,
            assessment_policy=(art2,),
            assessment_evidence=(),
            generation_policy=(),
            evicted_assessment=(),
            eviction_reasons=(),
            used_assessment_chars=art2.packed_char_count,
            max_tokens=100,
            used_assessment_tokens=10,
            cost_kind="tokens",
        )
        labeled, mapping = assign_citations(ctx)
        self.assertEqual(labeled[0][0], "E1")
        public = mapping_public(mapping)
        self.assertEqual(public[0]["source_url"], "https://example.invalid/ratc")
        self.assertEqual(public[0]["section_path"], ART2_PATH)

    def test_hard_token_budget_and_no_mid_unit_truncation(self) -> None:
        art2 = _item(_chunk(), (ORIGIN_POLICY,))
        focus = _item(
            _chunk(chunk_id="focus", section="2.2", section_path=FOCUS_PATH, text="Foco principal " * 20),
            (criterion_origin("focus_primary_secondary"),),
            rank=1,
        )
        scope = _item(
            _chunk(chunk_id="scope", section="2.2.1", section_path=SCOPE_PATH, text="Escopo APS " * 30),
            (criterion_origin("request_scope"),),
            rank=2,
        )
        items = (art2, focus, scope)
        counter = _counter()
        cost_fn = make_unit_cost_fn(counter, SERIALIZATION_V3_FULL)
        policy_cost = cost_fn(whole_chunk_unit(art2))
        result = select_assessment_context_tokens(
            items,
            max_tokens=policy_cost + 10,
            cost_fn=cost_fn,
            packing=load_packing_config(),
            selection=load_selection_config(),
            registry=load_criteria_registry(),
            applicable_criterion_ids=(
                "request_information_model",
                "focus_primary_secondary",
                "request_scope",
            ),
        )
        self.assertEqual(result.strategy, TOKEN_BUDGET_V1)
        used = sum(cost_fn(unit) for unit in result.assessment_packed)
        self.assertEqual(result.used_assessment_tokens, used)
        self.assertLessEqual(used, policy_cost + 10)
        originals = {item.chunk_id: item.text for item in items}
        for unit in result.assessment_packed:
            self.assertIn(unit.text, originals[unit.chunk_id])
            self.assertEqual(unit.packed_text, unit.text if not unit.span.governing_prefix else unit.packed_text)

    def test_token_selection_deterministic(self) -> None:
        art2 = _item(_chunk(), (ORIGIN_POLICY,))
        focus = _item(
            _chunk(chunk_id="focus", section="2.2", section_path=FOCUS_PATH, text="Foco principal e secundários."),
            (criterion_origin("focus_primary_secondary"),),
        )
        items = (art2, focus)
        cost_fn = make_unit_cost_fn(_counter(), SERIALIZATION_V3_COMPACT)
        kwargs = dict(
            max_tokens=5000,
            cost_fn=cost_fn,
            packing=load_packing_config(),
            selection=load_selection_config(),
            registry=load_criteria_registry(),
            applicable_criterion_ids=("request_information_model", "focus_primary_secondary"),
        )
        first = select_assessment_context_tokens(items, **kwargs)
        second = select_assessment_context_tokens(items, **kwargs)
        self.assertEqual(
            [u.evidence_unit_id for u in first.assessment_packed],
            [u.evidence_unit_id for u in second.assessment_packed],
        )
        self.assertEqual(first.used_assessment_tokens, second.used_assessment_tokens)

    def test_character_budget_mode_unchanged(self) -> None:
        result = _select(
            (
                _item(_chunk(), (ORIGIN_POLICY,)),
                _item(
                    _chunk(chunk_id="focus", section="2.2", section_path=FOCUS_PATH, text="Foco principal."),
                    (criterion_origin("focus_primary_secondary"),),
                ),
            ),
            max_chars=2000,
        )
        self.assertEqual(result.strategy, "budget_aware_assessment")
        self.assertEqual(result.cost_kind, "chars")
        self.assertIsNone(result.max_tokens)
        self.assertEqual(result.max_chars, 2000)
        self.assertGreater(result.used_assessment_chars, 0)

    def test_selector_source_has_no_gold(self) -> None:
        root = Path(__file__).resolve().parent.parent / "rag"
        for rel in (
            "packing/select.py",
            "generation/serialize.py",
            "generation/preflight.py",
            "generation/policy.py",
            "generation/context.py",
        ):
            blob = (root / rel).read_text(encoding="utf-8")
            self.assertNotIn("generation_gold", blob)
            self.assertNotIn("request_retrieval_gold", blob)
            self.assertNotIn("from rag.eval.request_gold", blob)
            self.assertNotIn("req-almost-empty", blob)

    def test_art3_item_iv_is_extractive(self) -> None:
        unit = whole_chunk_unit(
            _item(
                _chunk(chunk_id="art3", section="Art. 3º", section_path=ART3_PATH, text=ART3_TEXT),
                (criterion_origin("teleconsultor_response_boundaries"),),
            )
        )
        subset = select_generation_policy((unit,), mode=POLICY_ART3_ITEM_IV)
        self.assertTrue(subset)
        packed = subset[0].packed_text
        self.assertIn("IV -", packed)
        self.assertIn("sem caráter de prescrição direta ao paciente", packed)
        self.assertNotIn("identificador nacional do indivíduo", packed)
        self.assertIn(subset[0].text, ART3_TEXT)

    def test_token_budget_config_frozen_v3_contract(self) -> None:
        from rag.generation.prompt import SYSTEM_PROMPT_V3

        cfg = load_generation_config(
            DEFAULT_GENERATION_CONFIG_PATH.with_name("config_v3_token_budget.yaml")
        )
        v3 = load_generation_config(DEFAULT_GENERATION_CONFIG_PATH.with_name("config_v3.yaml"))
        self.assertEqual(cfg.prompt_version, "assist_grounded_v3")
        self.assertEqual(cfg.context_selection_mode, CONTEXT_TOKEN_BUDGET_V1)
        self.assertEqual(cfg.safety_margin_tokens, 64)
        self.assertEqual(cfg.decoding.max_tokens, 384)
        self.assertEqual(cfg.decoding.temperature, 0.0)
        self.assertEqual(cfg.decoding.seed, 1)
        self.assertEqual(cfg.schema_id, v3.schema_id)
        yaml_blob = cfg.path.read_text(encoding="utf-8")
        self.assertNotIn("req-", yaml_blob)
        labeled_ctx = _select(
            (_item(_chunk(), (ORIGIN_POLICY,)),),
            max_chars=2000,
        )
        labeled, mapping = assign_citations(labeled_ctx)
        messages = build_messages(
            RequestFields(doubts="Pergunta?"),
            labeled_units=labeled,
            citations=mapping,
            config=cfg,
        )
        self.assertEqual(messages[0]["content"], SYSTEM_PROMPT_V3)

    def test_placeholder_id_is_frozen(self) -> None:
        self.assertEqual(COST_PLACEHOLDER_ID, "E00")


if __name__ == "__main__":
    unittest.main()
