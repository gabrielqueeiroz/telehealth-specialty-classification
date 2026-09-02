"""Load and validate the versioned criteria registry (no chunk-id lookup)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from rag.eval.request_query import REQUEST_FIELDS

DEFAULT_CRITERIA_PATH = Path(__file__).resolve().parent / "criteria.yaml"

RULE_TYPES = frozenset(
    {
        "always",
        "field_empty",
        "field_non_empty",
        "min_empty_fields",
        "min_question_count",
        "max_doubts_chars",
        "min_doubts_chars",
        "min_numbered_items",
        "contains_tokens",
    }
)
APPLICABILITY_MODES = frozenset({"always", "any", "all"})
RESPONSIBILITIES = frozenset({"request_assessment", "generation_policy", "both"})
FORBIDDEN_CRITERION_KEYS = frozenset({"chunk_id", "chunk_ids", "scenario_id", "scenario_ids"})
ALLOWED_EMPTY_COUNT_FIELDS = frozenset(REQUEST_FIELDS)


class CriteriaError(ValueError):
    """Criteria YAML is invalid or hides a lookup table as retrieval."""


@dataclass(frozen=True)
class ExpectedSection:
    document_id: str
    section_path: str


@dataclass(frozen=True)
class ApplicabilityRule:
    type: str
    field: str | None = None
    fields: tuple[str, ...] = ()
    count: int | None = None
    tokens: tuple[str, ...] = ()


@dataclass(frozen=True)
class ApplicabilitySpec:
    mode: str
    rules: tuple[ApplicabilityRule, ...]


@dataclass(frozen=True)
class Criterion:
    criterion_id: str
    description: str
    source_justification: str
    query: str
    applicability: ApplicabilitySpec
    expected_guidance_role: str | None
    expected_sections: tuple[ExpectedSection, ...]
    responsibility: str
    assessment_scope: str
    generation_scope: str


@dataclass(frozen=True)
class UniversalPolicy:
    policy_id: str
    document_id: str
    section_path: str
    description: str
    guidance_role: str | None


@dataclass(frozen=True)
class CriteriaRegistry:
    registry_version: int
    criteria_set_id: str
    responsibilities_set_id: str
    chunking_config_id: str
    track_a_top_k: int
    track_b_top_k: int
    default_max_evidence_chars: int
    approx_generation_chars: int
    notes: str
    universal_policy: tuple[UniversalPolicy, ...]
    generation_policy: tuple[UniversalPolicy, ...]
    criteria: tuple[Criterion, ...]
    path: Path

    def criterion(self, criterion_id: str) -> Criterion:
        for row in self.criteria:
            if row.criterion_id == criterion_id:
                return row
        raise CriteriaError(f"unknown criterion_id {criterion_id!r}")

    def expected_keys(self) -> dict[str, frozenset[tuple[str, str]]]:
        return {
            row.criterion_id: frozenset(
                (s.document_id, s.section_path) for s in row.expected_sections
            )
            for row in self.criteria
        }

    def assessment_criterion_ids(self) -> tuple[str, ...]:
        return tuple(
            row.criterion_id
            for row in self.criteria
            if row.responsibility in {"request_assessment", "both"}
        )

    def generation_criterion_ids(self) -> frozenset[str]:
        return frozenset(
            row.criterion_id
            for row in self.criteria
            if row.responsibility in {"generation_policy", "both"}
        )


def _clean_text(value: object, *, field: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise CriteriaError(f"{field} must be a non-empty string")
    return " ".join(text.split())


def _parse_rule(criterion_id: str, raw: object, index: int) -> ApplicabilityRule:
    if not isinstance(raw, dict):
        raise CriteriaError(f"{criterion_id}: applicability.rules[{index}] must be a mapping")
    rtype = str(raw.get("type") or "").strip()
    if rtype not in RULE_TYPES:
        raise CriteriaError(f"{criterion_id}: unknown rule type {rtype!r}")
    field = str(raw["field"]).strip() if raw.get("field") is not None else None
    fields_raw = raw.get("fields") or []
    if fields_raw and not isinstance(fields_raw, list):
        raise CriteriaError(f"{criterion_id}: fields must be a list")
    fields = tuple(str(name).strip() for name in fields_raw)
    for name in fields:
        if name not in ALLOWED_EMPTY_COUNT_FIELDS:
            raise CriteriaError(f"{criterion_id}: unknown field {name!r}")
    if field is not None and field not in ALLOWED_EMPTY_COUNT_FIELDS:
        raise CriteriaError(f"{criterion_id}: unknown field {field!r}")
    count = raw.get("count")
    if count is not None:
        count = int(count)
        if count < 0:
            raise CriteriaError(f"{criterion_id}: count must be >= 0")
    tokens_raw = raw.get("tokens") or []
    if tokens_raw and not isinstance(tokens_raw, list):
        raise CriteriaError(f"{criterion_id}: tokens must be a list")
    tokens = tuple(str(token).strip() for token in tokens_raw if str(token).strip())
    if rtype == "field_empty" and not field:
        raise CriteriaError(f"{criterion_id}: field_empty requires field")
    if rtype == "field_non_empty" and not field:
        raise CriteriaError(f"{criterion_id}: field_non_empty requires field")
    if rtype == "min_empty_fields" and (count is None or not fields):
        raise CriteriaError(f"{criterion_id}: min_empty_fields requires count and fields")
    if rtype in {"min_question_count", "max_doubts_chars", "min_doubts_chars", "min_numbered_items"}:
        if count is None:
            raise CriteriaError(f"{criterion_id}: {rtype} requires count")
    if rtype == "contains_tokens" and not tokens:
        raise CriteriaError(f"{criterion_id}: contains_tokens requires tokens")
    return ApplicabilityRule(
        type=rtype,
        field=field,
        fields=fields,
        count=count,
        tokens=tokens,
    )


def _parse_applicability(criterion_id: str, raw: object) -> ApplicabilitySpec:
    if not isinstance(raw, dict):
        raise CriteriaError(f"{criterion_id}: applicability must be a mapping")
    mode = str(raw.get("mode") or "").strip()
    if mode not in APPLICABILITY_MODES:
        raise CriteriaError(f"{criterion_id}: applicability.mode must be always|any|all")
    rules_raw = raw.get("rules")
    if not isinstance(rules_raw, list) or not rules_raw:
        raise CriteriaError(f"{criterion_id}: applicability.rules must be a non-empty list")
    rules = tuple(_parse_rule(criterion_id, row, i) for i, row in enumerate(rules_raw))
    if mode == "always" and not any(rule.type == "always" for rule in rules):
        raise CriteriaError(f"{criterion_id}: mode=always requires an always rule")
    return ApplicabilitySpec(mode=mode, rules=rules)


def _parse_expected_sections(criterion_id: str, raw: object) -> tuple[ExpectedSection, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise CriteriaError(f"{criterion_id}: expected_sections must be a list")
    out: list[ExpectedSection] = []
    for i, row in enumerate(raw):
        if not isinstance(row, dict):
            raise CriteriaError(f"{criterion_id}: expected_sections[{i}] must be a mapping")
        if "chunk_id" in row:
            raise CriteriaError(f"{criterion_id}: expected_sections must not include chunk_id")
        doc = str(row.get("document_id") or "").strip()
        path = str(row.get("section_path") or "").strip()
        if not doc or not path:
            raise CriteriaError(
                f"{criterion_id}: expected_sections[{i}] needs document_id and section_path"
            )
        out.append(ExpectedSection(document_id=doc, section_path=path))
    return tuple(out)


def _parse_criterion(raw: object, index: int) -> Criterion:
    if not isinstance(raw, dict):
        raise CriteriaError(f"criteria[{index}] must be a mapping")
    forbidden = FORBIDDEN_CRITERION_KEYS & set(raw)
    if forbidden:
        raise CriteriaError(f"criteria[{index}] must not include {sorted(forbidden)}")
    cid = str(raw.get("criterion_id") or "").strip()
    if not cid:
        raise CriteriaError(f"criteria[{index}].criterion_id required")
    responsibility = str(raw.get("responsibility") or "request_assessment").strip()
    if responsibility not in RESPONSIBILITIES:
        raise CriteriaError(
            f"{cid}: responsibility must be request_assessment|generation_policy|both"
        )
    assessment_scope = str(raw.get("assessment_scope") or "").strip()
    generation_scope = str(raw.get("generation_scope") or "").strip()
    if responsibility == "both" and (not assessment_scope or not generation_scope):
        raise CriteriaError(
            f"{cid}: responsibility=both requires assessment_scope and generation_scope"
        )
    return Criterion(
        criterion_id=cid,
        description=_clean_text(raw.get("description"), field=f"{cid}.description"),
        source_justification=_clean_text(
            raw.get("source_justification"), field=f"{cid}.source_justification"
        ),
        query=_clean_text(raw.get("query"), field=f"{cid}.query"),
        applicability=_parse_applicability(cid, raw.get("applicability")),
        expected_guidance_role=(
            str(raw["expected_guidance_role"]).strip()
            if raw.get("expected_guidance_role")
            else None
        ),
        expected_sections=_parse_expected_sections(cid, raw.get("expected_sections")),
        responsibility=responsibility,
        assessment_scope=assessment_scope,
        generation_scope=generation_scope,
    )


def _parse_policy(raw: object, index: int) -> UniversalPolicy:
    if not isinstance(raw, dict):
        raise CriteriaError(f"universal_policy[{index}] must be a mapping")
    if "chunk_id" in raw:
        raise CriteriaError("universal_policy must select by document_id + section_path, not chunk_id")
    pid = str(raw.get("policy_id") or "").strip()
    doc = str(raw.get("document_id") or "").strip()
    path = str(raw.get("section_path") or "").strip()
    if not pid or not doc or not path:
        raise CriteriaError(f"universal_policy[{index}] needs policy_id, document_id, section_path")
    return UniversalPolicy(
        policy_id=pid,
        document_id=doc,
        section_path=path,
        description=_clean_text(raw.get("description"), field=f"{pid}.description"),
        guidance_role=(
            str(raw["guidance_role"]).strip() if raw.get("guidance_role") else None
        ),
    )


def load_criteria_registry(path: Path | None = None) -> CriteriaRegistry:
    criteria_path = path or DEFAULT_CRITERIA_PATH
    data = yaml.safe_load(criteria_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise CriteriaError("criteria registry must be a mapping")
    rows = data.get("criteria")
    if not isinstance(rows, list) or not rows:
        raise CriteriaError("criteria must be a non-empty list")
    criteria = tuple(_parse_criterion(row, i) for i, row in enumerate(rows))
    seen: set[str] = set()
    for row in criteria:
        if row.criterion_id in seen:
            raise CriteriaError(f"duplicate criterion_id {row.criterion_id!r}")
        seen.add(row.criterion_id)
        if "req-" in row.query.lower() or "req-" in row.criterion_id.lower():
            raise CriteriaError(f"{row.criterion_id}: scenario ids are not allowed in criteria")
    policies_raw = data.get("universal_policy") or []
    if not isinstance(policies_raw, list):
        raise CriteriaError("universal_policy must be a list")
    policies = tuple(_parse_policy(row, i) for i, row in enumerate(policies_raw))
    gen_raw = data.get("generation_policy") or []
    if not isinstance(gen_raw, list):
        raise CriteriaError("generation_policy must be a list")
    generation_policy = tuple(_parse_policy(row, i) for i, row in enumerate(gen_raw))
    return CriteriaRegistry(
        registry_version=int(data.get("registry_version") or 1),
        criteria_set_id=str(data.get("criteria_set_id") or "").strip() or "criteria_v1",
        responsibilities_set_id=str(data.get("responsibilities_set_id") or "").strip()
        or "responsibilities_v1",
        chunking_config_id=str(data.get("chunking_config_id") or "").strip(),
        track_a_top_k=int(data.get("track_a_top_k") or 5),
        track_b_top_k=int(data.get("track_b_top_k") or 3),
        default_max_evidence_chars=int(data.get("default_max_evidence_chars") or 8000),
        approx_generation_chars=int(data.get("approx_generation_chars") or 16384),
        notes=str(data.get("notes") or "").strip(),
        universal_policy=policies,
        generation_policy=generation_policy,
        criteria=criteria,
        path=criteria_path,
    )
