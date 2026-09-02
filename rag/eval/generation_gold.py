"""Load generation-evaluation gold (eval-only; runtime generation must not import this)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from rag.eval.gold import GoldError

DEFAULT_GENERATION_GOLD_PATH = Path(__file__).resolve().parent / "generation_gold.yaml"

EXPECTED_TYPES = frozenset(
    {
        "observed_absence",
        "thin_case_report",
        "missing_history_in_case",
        "missing_evolution_in_case",
        "exam_referenced_not_described",
        "vague_principal_question",
        "overly_broad_question",
        "multiple_competing_questions",
        "scope_mix",
        "format_choice",
        "telerregulation_evaluation",
        "specific_principal_question",
    }
)


@dataclass(frozen=True)
class ExpectedAssertion:
    type: str
    field: str | None = None


@dataclass(frozen=True)
class AcquisitionMiss:
    concept: str
    section_hint: str
    notes: str


@dataclass(frozen=True)
class GenerationScenarioGold:
    scenario_id: str
    well_formed_control: bool
    acquisition_misses: tuple[AcquisitionMiss, ...]
    expected: tuple[ExpectedAssertion, ...]
    forbidden: tuple[str, ...]


@dataclass(frozen=True)
class GenerationGoldSet:
    gold_version: int
    prompt_version: str
    global_forbidden: tuple[str, ...]
    scenarios: tuple[GenerationScenarioGold, ...]
    path: Path

    def by_id(self, scenario_id: str) -> GenerationScenarioGold:
        for row in self.scenarios:
            if row.scenario_id == scenario_id:
                return row
        raise GoldError(f"unknown generation gold scenario {scenario_id}")


def load_generation_gold(path: Path | None = None) -> GenerationGoldSet:
    gold_path = path or DEFAULT_GENERATION_GOLD_PATH
    data = yaml.safe_load(gold_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise GoldError("generation gold must be a mapping")
    rows = data.get("scenarios")
    if not isinstance(rows, list) or not rows:
        raise GoldError("generation gold scenarios required")
    scenarios = []
    for raw in rows:
        if not isinstance(raw, dict):
            raise GoldError("scenario must be a mapping")
        sid = str(raw.get("id") or "").strip()
        expected = []
        for item in raw.get("expected") or []:
            etype = str(item.get("type") or "").strip()
            if etype not in EXPECTED_TYPES:
                raise GoldError(f"{sid}: unknown expected type {etype}")
            expected.append(
                ExpectedAssertion(type=etype, field=str(item["field"]).strip() if item.get("field") else None)
            )
        misses = []
        for item in raw.get("acquisition_misses") or []:
            misses.append(
                AcquisitionMiss(
                    concept=str(item.get("concept") or "").strip(),
                    section_hint=str(item.get("section_hint") or "").strip(),
                    notes=str(item.get("notes") or "").strip(),
                )
            )
        scenarios.append(
            GenerationScenarioGold(
                scenario_id=sid,
                well_formed_control=bool(raw.get("well_formed_control")),
                acquisition_misses=tuple(misses),
                expected=tuple(expected),
                forbidden=tuple(str(x) for x in (raw.get("forbidden") or [])),
            )
        )
    forbidden = tuple(str(x) for x in (data.get("global_forbidden") or []))
    return GenerationGoldSet(
        gold_version=int(data.get("gold_version") or 1),
        prompt_version=str(data.get("prompt_version") or "").strip(),
        global_forbidden=forbidden,
        scenarios=tuple(scenarios),
        path=gold_path,
    )
