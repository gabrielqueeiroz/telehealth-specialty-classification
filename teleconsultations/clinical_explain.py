"""Utilitarios de explicabilidade clinica baseada em sinais textuais locais."""

from __future__ import annotations

from typing import Any


_SIGNAL_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("dor toracica", ("dor torac", "precordial", "angina")),
    ("dispneia", ("dispneia", "falta de ar", "dispneic")),
    ("cefaleia", ("cefaleia", "dor de cabeca", "enxaqueca")),
    ("febre", ("febre", "febril")),
    ("vomitos/nausea", ("vomito", "nausea", "emese")),
    ("diarreia", ("diarreia", "diarreica")),
    ("rash/lesao cutanea", ("rash", "lesao de pele", "prurido", "eritema", "dermatite")),
    ("trauma/dor osteomuscular", ("trauma", "fratura", "entorse", "dor lombar", "dor articular")),
    ("hipertensao", ("hipertens", "pressao alta")),
    ("diabetes", ("diabetes", "glicemia", "hiperglic")),
    ("gestacao", ("gestante", "gravidez", "obstetr")),
    ("quadro pediatrico", ("crianca", "pediatr", "lactente", "recem nascido")),
]

_RED_FLAG_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("dor toracica intensa", ("dor toracica intensa", "precordial intensa")),
    ("dispneia importante", ("dispneia intensa", "falta de ar intensa", "saturacao baixa")),
    ("deficit neurologico", ("hemiparesia", "afasia", "convuls", "rebaixamento de consciencia")),
    ("sangramento ativo", ("hemorrag", "sangramento ativo", "hematemese", "melena")),
]


def extract_clinical_signals(text: str, *, max_items: int = 5) -> dict[str, list[str]]:
    txt = (text or "").lower()
    signals: list[str] = []
    red_flags: list[str] = []
    for label, needles in _SIGNAL_RULES:
        if any(n in txt for n in needles):
            signals.append(label)
    for label, needles in _RED_FLAG_RULES:
        if any(n in txt for n in needles):
            red_flags.append(label)
    return {
        "signals": signals[:max_items],
        "red_flags": red_flags[:max_items],
    }


def render_clinical_nl(
    *,
    predicted_label: str,
    confidence: float | None,
    signals: list[str],
    red_flags: list[str],
    review_recommended: bool,
    block_for_human_review: bool,
    rationale_hint: str | None = None,
) -> str:
    conf_txt = "na" if confidence is None else f"{confidence:.2f}"
    sig_txt = ", ".join(signals) if signals else "sem sinais clinicos estruturados detectados"
    red_txt = ", ".join(red_flags) if red_flags else "nenhum red flag textual detectado"
    hint_txt = f" {rationale_hint}" if rationale_hint else ""
    if block_for_human_review:
        action = "Conduta sugerida: revisao humana obrigatoria."
    elif review_recommended:
        action = "Conduta sugerida: revisao humana recomendada."
    else:
        action = "Conduta sugerida: fluxo automatico com monitoramento."
    return (
        f"Hipotese principal: {predicted_label} (confianca={conf_txt}). "
        f"Sinais clinicos relevantes: {sig_txt}. "
        f"Red flags: {red_txt}.{hint_txt} "
        f"{action}"
    )


def parse_json_list_field(v: Any) -> list[str]:
    if isinstance(v, list):
        return [str(x) for x in v]
    return []
