"""Demografia do paciente (join teleconsultations + patients)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PATIENTS = REPO / "data/internal/patients_internal.csv"
DEFAULT_TELE = REPO / "teleconsultations/internal/teleconsultations_internal.csv"


def normalize_sex(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "desconhecido"
    s = str(value).strip().lower()
    if s in {"m", "masculino", "homem"}:
        return "masculino"
    if s in {"f", "feminino", "mulher"}:
        return "feminino"
    if s in {"", "nan", "none", "outro", "indeterminado", "ignorado"}:
        return "desconhecido" if s in {"", "nan", "none"} else "outro"
    return s


def compute_age_years(dob: pd.Series, ref: pd.Series) -> pd.Series:
    dob_ts = pd.to_datetime(dob, dayfirst=True, errors="coerce")
    ref_ts = pd.to_datetime(ref, errors="coerce", utc=True).dt.tz_localize(None)
    delta_days = (ref_ts - dob_ts).dt.days
    age = (delta_days / 365.25).round()
    age = age.where((age >= 0) & (age <= 120))
    return age


def build_demographic_prefix(age: object, sex: object) -> str:
    parts: list[str] = []
    if age is not None and not (isinstance(age, float) and pd.isna(age)):
        try:
            a = int(round(float(age)))
            if 0 <= a <= 120:
                parts.append(f"Idade: {a} anos.")
        except (TypeError, ValueError):
            pass
    sx = normalize_sex(sex)
    if sx != "desconhecido":
        label = sx.capitalize()
        parts.append(f"Sexo: {label}.")
    if not parts:
        return ""
    return " ".join(parts) + "\n\n"


def augment_primary_text_for_slm(primary_text: str, age: object, sex: object) -> str:
    prefix = build_demographic_prefix(age, sex)
    body = str(primary_text or "").strip()
    return f"{prefix}{body}" if prefix else body


def load_patients_table(path: Path | None = None) -> pd.DataFrame:
    p = Path(path) if path else DEFAULT_PATIENTS
    df = pd.read_csv(p, low_memory=False, encoding="utf-8", encoding_errors="replace")
    return df.rename(
        columns={
            "identification_sexo": "patient_sex_raw",
            "identification_dateofbirth": "patient_dob",
        }
    )


def enrich_cohort_frame(
    cohort_df: pd.DataFrame,
    *,
    tele_path: Path | None = None,
    patients_path: Path | None = None,
) -> pd.DataFrame:
    """Anexa idade/sexo e primary_text_slm a um cohort train/test."""
    tele = pd.read_csv(
        tele_path or DEFAULT_TELE,
        usecols=["teleconsultation_id", "patient_id", "registration_datetime"],
        low_memory=False,
        encoding="utf-8",
        encoding_errors="replace",
    )
    patients = load_patients_table(patients_path)[
        ["doc_id", "patient_sex_raw", "patient_dob"]
    ]

    out = cohort_df.copy()
    id_col = "case_id" if "case_id" in out.columns else "teleconsultation_id"
    out = out.merge(
        tele,
        left_on=id_col,
        right_on="teleconsultation_id",
        how="left",
    )
    out = out.merge(patients, left_on="patient_id", right_on="doc_id", how="left")

    ref_dt = out["registration_datetime"] if "registration_datetime" in out.columns else out.get("registration_datetime_x")
    out["patient_age"] = compute_age_years(out["patient_dob"], ref_dt)
    out["patient_sex"] = out["patient_sex_raw"].map(normalize_sex)
    out["primary_text_slm"] = [
        augment_primary_text_for_slm(t, a, s)
        for t, a, s in zip(
            out["primary_text"].astype(str),
            out["patient_age"],
            out["patient_sex"],
        )
    ]
    return out
