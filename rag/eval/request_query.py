"""Deterministic telehealth-request → retrieval query (no LLM)."""

from __future__ import annotations

from dataclasses import dataclass

REQUEST_FIELDS = (
    "doubts",
    "casedescription",
    "clinicalexam",
    "diagnostichypothesis",
    "medicalprescription",
)

FIELD_LABELS = {
    "doubts": "Dúvida principal",
    "casedescription": "Descrição do caso",
    "clinicalexam": "Exame clínico",
    "diagnostichypothesis": "Hipótese diagnóstica",
    "medicalprescription": "Prescrição/tratamento informado",
}

EMPTY_MARKER = "não informado"
EMPTY_POLICIES = ("explicit", "omit")

# Generic completeness probe: request *structure*, not scenario-specific clinical content.
COMPLETENESS_AUX_QUERY = (
    "Quais informações o registro de solicitação de teleconsultoria deve conter: "
    "dúvida principal direta, clara e específica; relato do caso clínico objetivo; "
    "sinais e sintomas; histórico clínico; resultados de exames; tratamentos em curso; "
    "evolução clínica."
)


@dataclass(frozen=True)
class RequestFields:
    doubts: str | None = None
    casedescription: str | None = None
    clinicalexam: str | None = None
    diagnostichypothesis: str | None = None
    medicalprescription: str | None = None

    def value(self, name: str) -> str:
        raw = getattr(self, name)
        if raw is None:
            return ""
        return str(raw).strip()


def is_empty(value: str | None) -> bool:
    return not (value or "").strip()


def build_request_query(
    fields: RequestFields,
    *,
    empty_policy: str = "explicit",
) -> str:
    """Build retrieval text from the five serving-style fields.

    ``explicit`` (default): keep every field label; empty values become
    ``não informado`` so absence is visible to the retriever.

    ``omit``: drop empty fields entirely (same skip rule as classification
    ``primary_text``, but with labeled lines rather than a bare concat).
    """
    if empty_policy not in EMPTY_POLICIES:
        raise ValueError(f"unknown empty_policy {empty_policy!r}")
    lines: list[str] = []
    for name in REQUEST_FIELDS:
        value = fields.value(name)
        label = FIELD_LABELS[name]
        if is_empty(value):
            if empty_policy == "omit":
                continue
            lines.append(f"{label}: {EMPTY_MARKER}")
        else:
            lines.append(f"{label}: {value}")
    return "\n".join(lines).strip()
