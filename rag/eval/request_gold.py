"""Load the request-style retrieval gold set (separate from document queries)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from rag.chunk.types import Chunk
from rag.eval.gold import GoldError, GoldTarget, RELEVANCE_LEVELS
from rag.eval.request_query import REQUEST_FIELDS, RequestFields

DEFAULT_REQUEST_GOLD_PATH = Path(__file__).resolve().parent / "request_retrieval_gold.yaml"

ISSUE_TAGS = frozenset(
    {
        "weak_case_description",
        "weak_signs_symptoms",
        "missing_history",
        "missing_exam",
        "exam_referenced_not_described",
        "missing_treatment",
        "missing_evolution",
        "vague_question",
        "overly_broad_question",
        "multiple_competing_questions",
        "clear_specific_question",
        "identifiable_primary_focus",
        "multiple_secondary_focuses",
        "poorly_defined_scope",
        "overly_broad_request",
        "format_construction",
        "well_formed_control",
    }
)


@dataclass(frozen=True)
class RequestScenario:
    scenario_id: str
    issues: tuple[str, ...]
    fields: RequestFields
    relevant: tuple[GoldTarget, ...]
    notes: str | None = None
    review: bool = False

    def primary(self) -> tuple[GoldTarget, ...]:
        return tuple(t for t in self.relevant if t.relevance == "primary")

    def keys(self, *, primary_only: bool) -> frozenset[tuple[str, str]]:
        targets = self.primary() if primary_only else self.relevant
        return frozenset((t.document_id, t.section_path) for t in targets)


@dataclass(frozen=True)
class RequestGoldSet:
    gold_version: int
    chunking_config_id: str
    benchmark: str
    scenarios: tuple[RequestScenario, ...]
    path: Path


def _parse_fields(scenario_id: str, raw: object) -> RequestFields:
    if not isinstance(raw, dict):
        raise GoldError(f"{scenario_id}: fields must be a mapping")
    unknown = set(raw) - set(REQUEST_FIELDS)
    if unknown:
        raise GoldError(f"{scenario_id}: unknown fields {sorted(unknown)}")
    values = {name: raw.get(name) for name in REQUEST_FIELDS}
    for name, value in values.items():
        if value is not None and not isinstance(value, str):
            raise GoldError(f"{scenario_id}.{name} must be a string or null")
    return RequestFields(**values)


def load_request_gold(path: Path | None = None) -> RequestGoldSet:
    gold_path = path or DEFAULT_REQUEST_GOLD_PATH
    data = yaml.safe_load(gold_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise GoldError("request gold must be a mapping")
    if str(data.get("benchmark") or "") != "request_style":
        raise GoldError("request gold.benchmark must be 'request_style'")
    rows = data.get("scenarios")
    if not isinstance(rows, list) or not rows:
        raise GoldError("request gold.scenarios must be a non-empty list")
    scenarios: list[RequestScenario] = []
    seen: set[str] = set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise GoldError(f"scenarios[{i}] must be a mapping")
        sid = str(row.get("id") or "").strip()
        if not sid or sid in seen:
            raise GoldError(f"scenarios[{i}].id missing or duplicate")
        seen.add(sid)
        issues_raw = row.get("issues") or []
        if not isinstance(issues_raw, list) or not issues_raw:
            raise GoldError(f"{sid}: issues required")
        issues: list[str] = []
        for tag in issues_raw:
            tag_s = str(tag).strip()
            if tag_s not in ISSUE_TAGS:
                raise GoldError(f"{sid}: unknown issue tag {tag_s!r}")
            issues.append(tag_s)
        relevant_raw = row.get("relevant") or []
        if not isinstance(relevant_raw, list) or not relevant_raw:
            raise GoldError(f"{sid}: relevant targets required")
        targets: list[GoldTarget] = []
        for j, target in enumerate(relevant_raw):
            if not isinstance(target, dict):
                raise GoldError(f"{sid}.relevant[{j}] must be a mapping")
            rel = str(target.get("relevance") or "primary")
            if rel not in RELEVANCE_LEVELS:
                raise GoldError(f"{sid}.relevant[{j}].relevance invalid")
            doc = str(target.get("document_id") or "").strip()
            path_label = str(target.get("section_path") or "").strip()
            if not doc or not path_label:
                raise GoldError(f"{sid}.relevant[{j}] needs document_id and section_path")
            targets.append(GoldTarget(doc, path_label, rel))
        if not any(t.relevance == "primary" for t in targets):
            raise GoldError(f"{sid}: at least one primary target is required")
        scenarios.append(
            RequestScenario(
                scenario_id=sid,
                issues=tuple(issues),
                fields=_parse_fields(sid, row.get("fields")),
                relevant=tuple(targets),
                notes=str(row["notes"]).strip() if row.get("notes") else None,
                review=bool(row.get("review", False)),
            )
        )
    return RequestGoldSet(
        gold_version=int(data.get("gold_version") or 1),
        chunking_config_id=str(data.get("chunking_config_id") or ""),
        benchmark=str(data.get("benchmark")),
        scenarios=tuple(scenarios),
        path=gold_path,
    )


def validate_request_gold_against_chunks(
    gold: RequestGoldSet, chunks: tuple[Chunk, ...]
) -> None:
    available = {(c.document_id, c.section_path) for c in chunks}
    missing: list[str] = []
    for scenario in gold.scenarios:
        for target in scenario.relevant:
            key = (target.document_id, target.section_path)
            if key not in available:
                missing.append(
                    f"{scenario.scenario_id}: {target.document_id} / {target.section_path}"
                )
    if missing:
        raise GoldError(
            "request gold labels missing from chunk artifacts:\n  " + "\n  ".join(missing)
        )
