"""Load frozen selection_v1 (no gold, no scenario identifiers)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_SELECTION_PATH = Path(__file__).resolve().parent / "selection.yaml"
STRATEGIES = ("criterion_evidence_unit", "budget_aware_assessment")


class SelectionConfigError(ValueError):
    """Selection YAML is invalid or contains gold/scenario leakage."""


@dataclass(frozen=True)
class SelectionWeights:
    new_section: int
    complementary: int
    rank_bonus_max: int
    extra_active_criterion: int
    deprioritized_parent_penalty: int


@dataclass(frozen=True)
class SelectionConfig:
    selection_version: int
    selection_set_id: str
    packing_set_id: str
    chunking_config_id: str
    strategies: tuple[str, ...]
    character_budgets: tuple[int, ...]
    enumerate_covering_limit: int
    assessment_policy_covers: frozenset[str]
    weights: SelectionWeights
    notes: str
    path: Path


def load_selection_config(path: Path | None = None) -> SelectionConfig:
    cfg_path = path or DEFAULT_SELECTION_PATH
    blob = cfg_path.read_text(encoding="utf-8")
    data = yaml.safe_load(blob)
    if not isinstance(data, dict):
        raise SelectionConfigError("selection config must be a mapping")
    values = " ".join(str(v) for k, v in data.items() if k != "notes")
    if "req-" in values.lower() or "scenario_id" in values.lower():
        raise SelectionConfigError("selection config must not contain scenario identifiers")
    strategies = tuple(str(s) for s in (data.get("strategies") or []))
    if not strategies or any(s not in STRATEGIES for s in strategies):
        raise SelectionConfigError("strategies must be the frozen selection_v1 set")
    budgets = tuple(int(x) for x in (data.get("character_budgets") or []))
    if len(budgets) < 2:
        raise SelectionConfigError("character_budgets must be a predeclared list")
    raw_w = data.get("weights") or {}
    if not isinstance(raw_w, dict):
        raise SelectionConfigError("weights must be a mapping")
    return SelectionConfig(
        selection_version=int(data.get("selection_version") or 1),
        selection_set_id=str(data.get("selection_set_id") or "selection_v1"),
        packing_set_id=str(data.get("packing_set_id") or "packing_v1"),
        chunking_config_id=str(data.get("chunking_config_id") or "chunk_v1"),
        strategies=strategies,
        character_budgets=budgets,
        enumerate_covering_limit=int(data.get("enumerate_covering_limit") or 18),
        assessment_policy_covers=frozenset(
            str(x) for x in (data.get("assessment_policy_covers") or [])
        ),
        weights=SelectionWeights(
            new_section=int(raw_w.get("new_section") or 500),
            complementary=int(raw_w.get("complementary") or 200),
            rank_bonus_max=int(raw_w.get("rank_bonus_max") or 20),
            extra_active_criterion=int(raw_w.get("extra_active_criterion") or 80),
            deprioritized_parent_penalty=int(raw_w.get("deprioritized_parent_penalty") or 400),
        ),
        notes=str(data.get("notes") or "").strip(),
        path=cfg_path,
    )
