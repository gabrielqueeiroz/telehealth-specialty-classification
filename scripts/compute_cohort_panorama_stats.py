"""
Calcula estatísticas brutas e pós-elegibilidade das coortes experimental e estável.

Saída JSON: teleconsultations/processed/eda_v2/cohort_panorama_stats.json
Atualize docs/tabela_coortes_experimentais.tex (bloco modelagem) se os números mudarem.
A narrativa da dissertação prioriza o bloco modelagem (elegibilidade operacional).

Uso (raiz do repo):
  python scripts/compute_cohort_panorama_stats.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from teleconsultations.dataset import build_classification_table  # noqa: E402

V2_FULL = REPO / "teleconsultations" / "internal" / "teleconsultations_internal_v2.csv"
OUT_JSON = REPO / "teleconsultations" / "processed" / "eda_v2" / "cohort_panorama_stats.json"
STABLE_CUTOFF = pd.Timestamp("2025-01-01", tz="UTC")


def _read(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, low_memory=False, encoding="utf-8", encoding_errors="replace")


def raw_stats(df: pd.DataFrame) -> dict:
    ts = pd.to_datetime(df["registration_datetime"], errors="coerce", utc=True)
    if "medicalspecialty_first" in df.columns:
        spec = df["medicalspecialty_first"].astype(str).str.strip()
    else:
        spec = pd.Series(dtype=str)
    spec = spec.replace({"nan": "", "None": ""})
    valid_spec = spec[spec.ne("")]
    return {
        "n_solicitacoes": int(len(df)),
        "n_especialidades": int(valid_spec.nunique()) if len(valid_spec) else 0,
        "dt_min": str(ts.min())[:10] if ts.notna().any() else "",
        "dt_max": str(ts.max())[:10] if ts.notna().any() else "",
    }


def model_stats(df: pd.DataFrame) -> dict:
    m = build_classification_table(
        df.copy(),
        with_code_dict=False,
        min_label_count=5,
        status="completed",
        include_cid10=False,
    )
    return {
        "n_solicitacoes": int(len(m)),
        "n_especialidades": int(m["specialty_label"].nunique()),
    }


def main() -> None:
    if not V2_FULL.is_file():
        raise FileNotFoundError(V2_FULL)
    df_full = _read(V2_FULL)
    ts = pd.to_datetime(df_full["registration_datetime"], errors="coerce", utc=True)
    df_stable = df_full.loc[ts >= STABLE_CUTOFF].copy()

    payload = {
        "source": str(V2_FULL),
        "coorte_experimental": {
            "bruto": raw_stats(df_full),
            "modelagem": model_stats(df_full),
        },
        "coorte_estavel": {
            "bruto": raw_stats(df_stable),
            "modelagem": model_stats(df_stable),
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(OUT_JSON.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
