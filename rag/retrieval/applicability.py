"""Deterministic criterion applicability from structural signals only."""

from __future__ import annotations

from rag.retrieval.schema import ApplicabilityRule, Criterion
from rag.retrieval.signals import RequestSignals, fold_text


def _rule_matches(rule: ApplicabilityRule, signals: RequestSignals) -> bool:
    if rule.type == "always":
        return True
    if rule.type == "field_empty":
        return signals.field_empty(rule.field or "")
    if rule.type == "field_non_empty":
        return not signals.field_empty(rule.field or "")
    if rule.type == "min_empty_fields":
        return signals.empty_count(rule.fields) >= int(rule.count or 0)
    if rule.type == "min_question_count":
        return signals.question_mark_count >= int(rule.count or 0)
    if rule.type == "max_doubts_chars":
        return signals.doubts_chars <= int(rule.count or 0)
    if rule.type == "min_doubts_chars":
        return signals.doubts_chars >= int(rule.count or 0)
    if rule.type == "min_numbered_items":
        return signals.numbered_item_count >= int(rule.count or 0)
    if rule.type == "contains_tokens":
        blob = signals.folded_field_text
        return any(fold_text(token) in blob for token in rule.tokens)
    return False


def criterion_applies(criterion: Criterion, signals: RequestSignals) -> bool:
    matches = tuple(_rule_matches(rule, signals) for rule in criterion.applicability.rules)
    mode = criterion.applicability.mode
    if mode == "always":
        return True
    if mode == "all":
        return all(matches)
    return any(matches)


def applicable_criteria(criteria: tuple[Criterion, ...], signals: RequestSignals) -> tuple[Criterion, ...]:
    return tuple(row for row in criteria if criterion_applies(row, signals))
