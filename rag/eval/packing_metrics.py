"""Packing coverage and context metrics (eval-only; packer does not import gold)."""

from __future__ import annotations

import statistics
from typing import Iterable

from rag.eval.assembly_metrics import AssemblyCoverage
from rag.eval.request_gold import RequestScenario
from rag.packing.units import EvidenceUnit
from rag.retrieval.evidence import EvidenceItem


def score_units(scenario: RequestScenario, units: tuple[EvidenceUnit, ...]) -> AssemblyCoverage:
    primary = scenario.keys(primary_only=True)
    present = primary & {unit.key() for unit in units}
    n_primary = len(primary) or 1
    missing = tuple(sorted(primary - present))
    coverage = len(present) / n_primary
    return AssemblyCoverage(
        scenario_id=scenario.scenario_id,
        n_primary=len(primary),
        n_primary_present=len(present),
        coverage=coverage,
        complete=bool(primary) and len(present) == len(primary),
        missing_primary=missing,
    )


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(statistics.median(values))


def size_stats(values: list[int]) -> dict:
    if not values:
        return {"mean": 0.0, "median": 0.0, "max": 0, "min": 0}
    return {
        "mean": round(sum(values) / len(values), 1),
        "median": _median([float(v) for v in values]),
        "max": max(values),
        "min": min(values),
    }


def preservation_rate(
    acquired: Iterable[EvidenceItem | EvidenceUnit],
    packed: tuple[EvidenceUnit, ...],
    *,
    role: str,
) -> float:
    acquired_keys = {
        (row.document_id, row.section_path)
        for row in acquired
        if getattr(row, "guidance_role", None) == role
    }
    if not acquired_keys:
        return 1.0
    packed_keys = {(u.document_id, u.section_path) for u in packed}
    return len(acquired_keys & packed_keys) / len(acquired_keys)


def evidence_efficiency(n_gold_present: int, packed_chars: int) -> float:
    if packed_chars <= 0:
        return 0.0
    return n_gold_present / packed_chars
