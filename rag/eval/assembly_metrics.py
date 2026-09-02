"""Coverage metrics for assembled evidence sets (not a single ranked query)."""

from __future__ import annotations

from dataclasses import dataclass

from rag.eval.request_gold import RequestScenario
from rag.retrieval.evidence import EvidenceItem


def _keys(items: tuple[EvidenceItem, ...]) -> set[tuple[str, str]]:
    return {item.key() for item in items}


@dataclass(frozen=True)
class AssemblyCoverage:
    scenario_id: str
    n_primary: int
    n_primary_present: int
    coverage: float
    complete: bool
    missing_primary: tuple[tuple[str, str], ...]

    @property
    def any_evidence(self) -> bool:
        return self.n_primary_present > 0


def score_evidence_set(
    scenario: RequestScenario,
    items: tuple[EvidenceItem, ...],
) -> AssemblyCoverage:
    primary = scenario.keys(primary_only=True)
    present = primary & _keys(items)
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


def aggregate_assembly(
    rows: tuple[AssemblyCoverage, ...],
    *,
    total_primary_labels: int,
    total_primary_present: int,
) -> dict:
    n = len(rows) or 1
    return {
        "n": len(rows),
        "full_evidence_set_coverage": (
            total_primary_present / total_primary_labels if total_primary_labels else 0.0
        ),
        "mean_scenario_coverage": sum(row.coverage for row in rows) / n,
        "complete_scenario_rate": sum(row.complete for row in rows) / n,
        "any_evidence_rate": sum(row.any_evidence for row in rows) / n,
    }
