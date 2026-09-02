"""Load the frozen packing_v1 configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_PACKING_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"

STRATEGIES = (
    "naive_prefix",
    "criterion_whole_chunk",
    "criterion_evidence_unit",
)


class PackingConfigError(ValueError):
    """Packing YAML is invalid or contains gold/scenario leakage."""


@dataclass(frozen=True)
class PackingConfig:
    packing_version: int
    packing_set_id: str
    chunking_config_id: str
    strategies: tuple[str, ...]
    character_budgets: tuple[int, ...]
    generation_context_tokens: int
    scaffold_placeholder_tokens: int
    reserved_output_tokens: int
    near_duplicate_jaccard: float
    parent_token_overlap_suppress: float
    figure_parent_max_chars: int
    min_paragraph_chars: int
    ratc_covered_criteria: frozenset[str]
    notes: str
    path: Path


def load_packing_config(path: Path | None = None) -> PackingConfig:
    cfg_path = path or DEFAULT_PACKING_CONFIG_PATH
    blob = cfg_path.read_text(encoding="utf-8")
    data = yaml.safe_load(blob)
    if not isinstance(data, dict):
        raise PackingConfigError("packing config must be a mapping")
    values = " ".join(str(v) for k, v in data.items() if k != "notes")
    if "req-" in values.lower() or "scenario_id" in values.lower():
        raise PackingConfigError("packing config must not contain scenario identifiers")
    strategies = tuple(str(s) for s in (data.get("strategies") or []))
    if not strategies or any(s not in STRATEGIES for s in strategies):
        raise PackingConfigError("strategies must be the frozen packing_v1 set")
    budgets = tuple(int(x) for x in (data.get("character_budgets") or []))
    if len(budgets) < 2:
        raise PackingConfigError("character_budgets must be a predeclared list")
    covered = frozenset(str(x) for x in (data.get("ratc_covered_criteria") or []))
    return PackingConfig(
        packing_version=int(data.get("packing_version") or 1),
        packing_set_id=str(data.get("packing_set_id") or "packing_v1"),
        chunking_config_id=str(data.get("chunking_config_id") or "chunk_v1"),
        strategies=strategies,
        character_budgets=budgets,
        generation_context_tokens=int(data.get("generation_context_tokens") or 4096),
        scaffold_placeholder_tokens=int(data.get("scaffold_placeholder_tokens") or 400),
        reserved_output_tokens=int(data.get("reserved_output_tokens") or 768),
        near_duplicate_jaccard=float(data.get("near_duplicate_jaccard") or 0.9),
        parent_token_overlap_suppress=float(data.get("parent_token_overlap_suppress") or 0.75),
        figure_parent_max_chars=int(data.get("figure_parent_max_chars") or 500),
        min_paragraph_chars=int(data.get("min_paragraph_chars") or 80),
        ratc_covered_criteria=covered,
        notes=str(data.get("notes") or "").strip(),
        path=cfg_path,
    )
