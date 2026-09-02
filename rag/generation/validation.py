"""Strict schema and citation validation. Does not rewrite claims."""

from __future__ import annotations

from typing import Any

from rag.generation.citations import CitationMap, extract_cited_ids, normalize_citation_id
from rag.generation.parse import success_class
from rag.generation.schemas import (
    ALLOWED_TOP_LEVEL,
    ALLOWED_TOP_LEVEL_V3,
    ASSESSMENT_VALUES,
    CATEGORY_VALUES,
    ISSUE_FIELDS_V3,
    ISSUE_TYPES_V3,
    SCHEMA_COMPACT_ISSUES_V3,
    SCHEMA_OBSERVATIONS_V1,
    STATUS_VALUES,
)

VALIDITY_STRICT = "strict"
VALIDITY_SCHEMA_FAIL = "schema_invalid"
VALIDITY_CITATION_FAIL = "invalid_citation"
VALIDITY_MALFORMED = "malformed"


def _as_str_list(value: object, *, field: str, errors: list[str]) -> list[str]:
    if not isinstance(value, list):
        errors.append(f"{field} must be a list")
        return []
    out: list[str] = []
    for i, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            errors.append(f"{field}[{i}] must be a non-empty string")
            continue
        out.append(item.strip())
    return out


def _normalize_ids(raw: object, *, field: str, errors: list[str]) -> list[str]:
    if not isinstance(raw, list):
        errors.append(f"{field} must be a list of citation ids")
        return []
    out: list[str] = []
    for i, item in enumerate(raw):
        token = normalize_citation_id(str(item))
        if not token or token[0] not in {"E", "G"} or not token[1:].isdigit():
            errors.append(f"{field}[{i}] is not a citation id")
            continue
        out.append(token)
    return out


def _finish(
    *,
    parse_status: str,
    errors: list[str],
    unknown_ids: list[str],
    all_cited: list[str],
    normalized: dict | None,
) -> dict:
    unique_cited = tuple(dict.fromkeys(all_cited))
    if parse_status == "malformed":
        validity = VALIDITY_MALFORMED
    elif unknown_ids:
        validity = VALIDITY_CITATION_FAIL
    elif errors:
        validity = VALIDITY_SCHEMA_FAIL
    else:
        validity = VALIDITY_STRICT
    klass = success_class(parse_status=parse_status, validity=validity)
    return {
        "ok": klass in {"exact_valid", "recovered_valid"},
        "strict_ok": klass == "exact_valid",
        "success_class": klass,
        "validity": validity,
        "parse_status": parse_status,
        "errors": errors,
        "unknown_citation_ids": unknown_ids,
        "cited_ids": list(unique_cited),
        "normalized": normalized,
    }


def validate_parsed_output(
    obj: dict[str, Any] | None,
    *,
    citations: CitationMap,
    parse_status: str,
    schema_id: str = SCHEMA_OBSERVATIONS_V1,
    require_issue_evidence_ids: bool = False,
    require_needs_review_issues: bool = False,
) -> dict:
    if schema_id == SCHEMA_COMPACT_ISSUES_V3:
        return _validate_v3(
            obj,
            citations=citations,
            parse_status=parse_status,
            require_issue_evidence_ids=require_issue_evidence_ids,
            require_needs_review_issues=require_needs_review_issues,
        )
    return _validate_v1(obj, citations=citations, parse_status=parse_status)


def _validate_v1(
    obj: dict[str, Any] | None,
    *,
    citations: CitationMap,
    parse_status: str,
) -> dict:
    errors: list[str] = []
    unknown_ids: list[str] = []
    if obj is None:
        return _finish(
            parse_status=parse_status,
            errors=["no json object"],
            unknown_ids=[],
            all_cited=[],
            normalized=None,
        )
    extra = sorted(set(obj) - ALLOWED_TOP_LEVEL)
    missing = sorted(ALLOWED_TOP_LEVEL - set(obj))
    if extra:
        errors.append(f"unknown top-level fields: {extra}")
    if missing:
        errors.append(f"missing top-level fields: {missing}")
    assessment = obj.get("assessment")
    if assessment not in ASSESSMENT_VALUES:
        errors.append("invalid assessment")
    observations = obj.get("observations")
    if not isinstance(observations, list):
        errors.append("observations must be a list")
        observations = []
    well = obj.get("well_supported_elements")
    if not isinstance(well, list):
        errors.append("well_supported_elements must be a list")
        well = []
    limitations = _as_str_list(obj.get("limitations"), field="limitations", errors=errors)

    all_cited: list[str] = []
    for i, row in enumerate(observations):
        if not isinstance(row, dict):
            errors.append(f"observations[{i}] must be an object")
            continue
        extra_row = sorted(set(row) - {"category", "observation", "status", "evidence_ids"})
        if extra_row:
            errors.append(f"observations[{i}] unknown fields: {extra_row}")
        if row.get("category") not in CATEGORY_VALUES:
            errors.append(f"observations[{i}].category invalid")
        text = row.get("observation")
        if not isinstance(text, str) or not text.strip():
            errors.append(f"observations[{i}].observation empty")
        if row.get("status") not in STATUS_VALUES:
            errors.append(f"observations[{i}].status invalid")
        ids = _normalize_ids(row.get("evidence_ids"), field=f"observations[{i}].evidence_ids", errors=errors)
        all_cited.extend(ids)
        if row.get("status") == "structural_issue" and not ids:
            errors.append(f"observations[{i}] structural_issue requires evidence_ids")
        for token in extract_cited_ids(text if isinstance(text, str) else ""):
            all_cited.append(token)

    for i, row in enumerate(well):
        if not isinstance(row, dict):
            errors.append(f"well_supported_elements[{i}] must be an object")
            continue
        extra_row = sorted(set(row) - {"observation", "evidence_ids"})
        if extra_row:
            errors.append(f"well_supported_elements[{i}] unknown fields: {extra_row}")
        text = row.get("observation")
        if not isinstance(text, str) or not text.strip():
            errors.append(f"well_supported_elements[{i}].observation empty")
        ids = _normalize_ids(
            row.get("evidence_ids"),
            field=f"well_supported_elements[{i}].evidence_ids",
            errors=errors,
        )
        if not ids:
            errors.append(f"well_supported_elements[{i}] requires evidence_ids")
        all_cited.extend(ids)
        for token in extract_cited_ids(text if isinstance(text, str) else ""):
            all_cited.append(token)

    for token in extract_cited_ids(" ".join(limitations)):
        all_cited.append(token)

    allowed = citations.ids()
    for token in dict.fromkeys(all_cited):
        if token not in allowed:
            unknown_ids.append(token)
            errors.append(f"unknown citation {token}")

    return _finish(
        parse_status=parse_status,
        errors=errors,
        unknown_ids=unknown_ids,
        all_cited=all_cited,
        normalized={
            "assessment": assessment if assessment in ASSESSMENT_VALUES else None,
            "observations": observations,
            "well_supported_elements": well,
            "limitations": limitations,
        }
        if isinstance(observations, list) and isinstance(well, list)
        else None,
    )


def _validate_v3(
    obj: dict[str, Any] | None,
    *,
    citations: CitationMap,
    parse_status: str,
    require_issue_evidence_ids: bool = False,
    require_needs_review_issues: bool = False,
) -> dict:
    errors: list[str] = []
    unknown_ids: list[str] = []
    if obj is None:
        return _finish(
            parse_status=parse_status,
            errors=["no json object"],
            unknown_ids=[],
            all_cited=[],
            normalized=None,
        )
    extra = sorted(set(obj) - ALLOWED_TOP_LEVEL_V3)
    missing = sorted(ALLOWED_TOP_LEVEL_V3 - set(obj))
    if extra:
        errors.append(f"unknown top-level fields: {extra}")
    if missing:
        errors.append(f"missing top-level fields: {missing}")
    assessment = obj.get("assessment")
    if assessment not in ASSESSMENT_VALUES:
        errors.append("invalid assessment")
    issues = obj.get("issues")
    if not isinstance(issues, list):
        errors.append("issues must be a list")
        issues = []
    limitations = _as_str_list(obj.get("limitations"), field="limitations", errors=errors)
    if assessment == "sufficient" and issues:
        errors.append("sufficient assessment must have empty issues")
    if require_needs_review_issues and assessment == "needs_review" and not issues:
        errors.append("needs_review assessment requires at least one issue")

    all_cited: list[str] = []
    for i, row in enumerate(issues):
        if not isinstance(row, dict):
            errors.append(f"issues[{i}] must be an object")
            continue
        extra_row = sorted(set(row) - {"type", "field", "message", "evidence_ids"})
        if extra_row:
            errors.append(f"issues[{i}] unknown fields: {extra_row}")
        if row.get("type") not in ISSUE_TYPES_V3:
            errors.append(f"issues[{i}].type invalid")
        field = row.get("field")
        if field is not None and field not in ISSUE_FIELDS_V3:
            errors.append(f"issues[{i}].field invalid")
        text = row.get("message")
        if not isinstance(text, str) or not text.strip():
            errors.append(f"issues[{i}].message empty")
        ids = _normalize_ids(row.get("evidence_ids"), field=f"issues[{i}].evidence_ids", errors=errors)
        g_ids = [cid for cid in ids if cid.startswith("G")]
        if g_ids:
            errors.append(f"issues[{i}] generation-policy IDs cannot support an assessment issue: {g_ids}")
        e_ids = [cid for cid in ids if cid.startswith("E")]
        if require_issue_evidence_ids and not e_ids:
            errors.append(f"issues[{i}] requires at least one assessment evidence id")
        if row.get("type") == "structural" and not ids:
            errors.append(f"issues[{i}] structural requires evidence_ids")
        all_cited.extend(ids)
        for token in extract_cited_ids(text if isinstance(text, str) else ""):
            if token.startswith("G"):
                errors.append(f"issues[{i}] generation-policy ID {token} cannot support an assessment issue")
            all_cited.append(token)

    for token in extract_cited_ids(" ".join(limitations)):
        all_cited.append(token)

    allowed = citations.ids()
    for token in dict.fromkeys(all_cited):
        if token not in allowed:
            unknown_ids.append(token)
            errors.append(f"unknown citation {token}")

    return _finish(
        parse_status=parse_status,
        errors=errors,
        unknown_ids=unknown_ids,
        all_cited=all_cited,
        normalized={
            "assessment": assessment if assessment in ASSESSMENT_VALUES else None,
            "issues": issues,
            "limitations": limitations,
        }
        if isinstance(issues, list)
        else None,
    )
