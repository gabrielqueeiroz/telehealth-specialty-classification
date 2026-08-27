"""
Explicabilidade operacional leve para triagem (sem SHAP pesado).

- `build_operational_explanation_probs`: RF/shadow com vetor de probabilidades por classe.
- `build_operational_explanation_generation`: modo gerativo SLM (sem distribuicao completa),
  politica discreta conservadora para classes criticas e fallback.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def build_operational_explanation_probs(
    *,
    probs: np.ndarray,
    labels: list[str],
    suggestions: list[str],
    threshold: float,
    low_confidence_threshold: float,
    ciap_codes: list[str],
    critical_classes: list[str],
    critical_ambiguity_margin: float = 0.12,
    critical_strong_confidence: float = 0.55,
) -> dict:
    critical_set = set(critical_classes)
    order = np.argsort(probs)[::-1]
    top1_idx = int(order[0])
    top2_idx = int(order[1]) if len(order) > 1 else top1_idx
    has_top3 = len(order) > 2
    top3_idx = int(order[2]) if has_top3 else top1_idx
    top1_prob = float(probs[top1_idx])
    top2_prob = float(probs[top2_idx])
    top3_prob = float(probs[top3_idx])
    margin_top1_top2 = float(top1_prob - top2_prob)
    margin_top2_top3 = float(top2_prob - top3_prob) if has_top3 else 1.0
    is_fallback = suggestions == ["Sem sugestao"]

    lab1 = labels[top1_idx]
    lab2 = labels[top2_idx]
    lab3 = labels[top3_idx]
    is_critical_top1 = lab1 in critical_set
    is_critical_top2 = lab2 in critical_set
    is_critical_top3 = (lab3 in critical_set) if has_top3 else False

    risk_flags: list[str] = []
    if top1_prob < low_confidence_threshold:
        risk_flags.append("low_confidence")
    if margin_top1_top2 < 0.08:
        risk_flags.append("high_ambiguity")
    if is_critical_top1 and top1_prob < max(threshold + 0.05, 0.5):
        risk_flags.append("critical_class_low_confidence")
    if is_fallback:
        risk_flags.append("fallback_triggered")
    if is_critical_top2 and margin_top1_top2 < critical_ambiguity_margin:
        risk_flags.append("critical_runner_up_close")
    if is_critical_top1 and margin_top1_top2 < critical_ambiguity_margin:
        risk_flags.append("critical_winner_tight_race")
    if is_critical_top1 and top1_prob < critical_strong_confidence:
        risk_flags.append("critical_below_strong_confidence_bar")
    if has_top3 and is_critical_top3 and margin_top2_top3 < critical_ambiguity_margin:
        risk_flags.append("critical_third_place_close")

    positives: list[dict] = []
    if ciap_codes:
        positives.append({"type": "ciap_codes_present", "items": ciap_codes})
    positives.append({"type": "top1_confidence", "label": lab1, "value": round(top1_prob, 4)})
    if len(suggestions) > 1 and not is_fallback:
        positives.append({"type": "multiple_plausible_specialties", "count": len(suggestions)})

    negatives: list[dict] = []
    if top1_prob < threshold:
        negatives.append({"type": "below_threshold_top1", "value": round(top1_prob, 4)})
    if margin_top1_top2 < 0.08:
        negatives.append({"type": "small_margin_top1_top2", "value": round(margin_top1_top2, 4)})
    if not ciap_codes:
        negatives.append({"type": "no_active_ciap_code"})

    block_reasons: list[str] = []
    if is_critical_top2 and margin_top1_top2 < critical_ambiguity_margin:
        block_reasons.append("critical_top2_tight_margin")
    if is_critical_top1 and margin_top1_top2 < critical_ambiguity_margin:
        block_reasons.append("critical_top1_tight_margin")
    if is_critical_top1 and top1_prob < critical_strong_confidence:
        block_reasons.append("critical_top1_below_strong_confidence")
    if has_top3 and is_critical_top3 and margin_top2_top3 < critical_ambiguity_margin:
        block_reasons.append("critical_top3_close_to_top2")
    _ops_risk_flags = {
        "low_confidence",
        "high_ambiguity",
        "critical_class_low_confidence",
        "fallback_triggered",
    }
    if is_critical_top1 and any(f in _ops_risk_flags for f in risk_flags):
        block_reasons.append("critical_top1_operational_risk")

    block_for_human_review = len(block_reasons) > 0

    return {
        "explanation_type": "operational_light_v2",
        "policy": {
            "critical_ambiguity_margin": critical_ambiguity_margin,
            "critical_strong_confidence": critical_strong_confidence,
        },
        "top1_label": lab1,
        "top1_confidence": round(top1_prob, 4),
        "top2_label": lab2,
        "top2_confidence": round(top2_prob, 4),
        "top3_label": lab3 if has_top3 else None,
        "top3_confidence": round(top3_prob, 4) if has_top3 else None,
        "margin_top1_top2": round(margin_top1_top2, 4),
        "margin_top2_top3": round(margin_top2_top3, 4),
        "suggested_labels": suggestions,
        "factors_positive": positives,
        "factors_negative": negatives,
        "risk_flags": risk_flags,
        "is_critical_top1": bool(is_critical_top1),
        "is_critical_top2": bool(is_critical_top2),
        "is_critical_top3": bool(is_critical_top3),
        "review_recommended": bool(is_fallback or len(risk_flags) > 0),
        "block_reasons": block_reasons,
        "block_for_human_review": block_for_human_review,
    }


def build_operational_explanation_generation(
    pred_label: str,
    *,
    critical_classes: Sequence[str],
    fallback_label: str = "Sem sugestao",
    escalate_critical_to_review: bool = True,
) -> dict:
    """
    Politica para avaliacao gerativa (top1 extraida do texto, sem softmax por classe).

    Por omissao, qualquer predicao em classe critica exige revisao humana (conservador).
    Desligue `escalate_critical_to_review` apenas para experimentacao controlada.
    """
    critical_set = set(critical_classes)
    is_fallback = pred_label == fallback_label
    risk_flags: list[str] = []
    block_reasons: list[str] = []

    if is_fallback:
        risk_flags.append("fallback_triggered")
        block_reasons.append("fallback_requires_human_routing")
    elif pred_label in critical_set and escalate_critical_to_review:
        risk_flags.append("critical_specialty_predicted")
        block_reasons.append("critical_specialty_escalation_policy")

    review_recommended = bool(is_fallback or len(risk_flags) > 0)
    block_for_human_review = len(block_reasons) > 0

    return {
        "explanation_type": "operational_generation_discrete_v1",
        "predicted_label": pred_label,
        "is_critical_prediction": bool(not is_fallback and pred_label in critical_set),
        "risk_flags": risk_flags,
        "block_reasons": block_reasons,
        "review_recommended": review_recommended,
        "block_for_human_review": block_for_human_review,
        "note": "Sem distribuicao de probabilidade por classe no modo gerativo; margens nao aplicaveis.",
    }


def render_operational_generation_nl(expl: dict) -> str:
    """Converte explicabilidade operacional discreta para texto legivel."""
    pred = str(expl.get("predicted_label", "Sem sugestao"))
    is_critical = bool(expl.get("is_critical_prediction", False))
    review = bool(expl.get("review_recommended", False))
    blocked = bool(expl.get("block_for_human_review", False))
    reasons = [str(x) for x in (expl.get("block_reasons") or [])]
    flags = [str(x) for x in (expl.get("risk_flags") or [])]

    parts = [f"Predicao sugerida: {pred}."]
    if is_critical:
        parts.append("Classe critica detectada.")
    else:
        parts.append("Classe nao critica.")
    if flags:
        parts.append(f"Sinais de risco: {', '.join(flags)}.")
    if blocked:
        reason_txt = ", ".join(reasons) if reasons else "politica operacional"
        parts.append(f"Encaminhar para revisao humana (bloqueio ativo: {reason_txt}).")
    elif review:
        parts.append("Revisao humana recomendada.")
    else:
        parts.append("Fluxo automatico permitido.")
    return " ".join(parts)
