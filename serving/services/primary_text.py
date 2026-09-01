"""Build primary_text with the same rules as the research dataset pipeline.

Reuses:
- `teleconsultations.dataset.default_text_columns`
- `teleconsultations.preprocessing.codes.normalize_clinical_text`

Mirrors `teleconsultations.dataset.build_classification_table` row concat:
join present field values via normalize_clinical_text (uppercase, whitespace
collapse). Empty/None fields are skipped the same way as falsy parts there.
"""

from __future__ import annotations

from teleconsultations.dataset import default_text_columns
from teleconsultations.preprocessing.codes import normalize_clinical_text

FIELD_NAMES = tuple(default_text_columns())


class EmptyClinicalTextError(ValueError):
    """Effective clinical text is empty after normalization."""


def build_primary_text_from_fields(
    *,
    doubts: str | None = None,
    casedescription: str | None = None,
    clinicalexam: str | None = None,
    diagnostichypothesis: str | None = None,
    medicalprescription: str | None = None,
) -> str:
    """Construct primary_text from the five canonical clinical fields."""
    by_name = {
        "doubts": doubts,
        "casedescription": casedescription,
        "clinicalexam": clinicalexam,
        "diagnostichypothesis": diagnostichypothesis,
        "medicalprescription": medicalprescription,
    }
    parts: list[str] = []
    for name in FIELD_NAMES:
        raw = by_name[name]
        if raw is None:
            continue
        s = str(raw)
        if not s.strip():
            continue
        parts.append(s)

    text = normalize_clinical_text(*parts)
    if not text:
        raise EmptyClinicalTextError("effective clinical text is empty")
    return text
