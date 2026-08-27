"""
Metricas complementares para EDA v2 (escopo fechado, reprodutivel).

Inclui:
- Resumo por arquivo (datas, entropia de rotulo bruto, texto, pacientes)
- **CIAP no texto**: alinhado a `extract_text_codes` + concatenacao de campos
  como em `build_classification_table` (via `default_text_columns`)
- Duas coortes por dataset:
  - `raw_text`: todas as linhas do CSV com texto clinico nao vazio (gestao /
    qualidade de registro; **nao** exige `completed` nem rotulo valido)
  - `modeling_shadow_like`: `build_classification_table` com `status=completed`,
    `min_label_count=5`, mesma logica de features do experimento shadow RF

Gera:
  teleconsultations/processed/eda_v2/supplement_dataset_summary.csv
  teleconsultations/processed/eda_v2/supplement_ciap_cohorts.csv
  teleconsultations/processed/eda_v2/supplement_metrics.json

Uso (raiz do repo):
  python scripts/eda_supplement_metrics.py
  python scripts/eda_supplement_metrics.py --datasets full stable
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

OUT_DIR = REPO / "teleconsultations" / "processed" / "eda_v2"

DEFAULT_PATHS: dict[str, Path] = {
    "full": REPO / "teleconsultations" / "internal" / "teleconsultations_internal_v2.csv",
    "stable": REPO / "teleconsultations" / "internal" / "teleconsultations_internal.csv",
    "v1cut": REPO / "teleconsultations" / "internal" / "teleconsultations_internal_v1_stable_2025_01_to_2026_03_03.csv",
}

from teleconsultations.dataset import (  # noqa: E402
    build_classification_table,
    default_text_columns,
)
from teleconsultations.preprocessing.codes import extract_text_codes, normalize_clinical_text  # noqa: E402


def _entropy(counts: np.ndarray) -> float:
    p = counts[counts > 0].astype(float)
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


def _label_series(df: pd.DataFrame) -> pd.Series:
    if "medicalspecialty_norm" in df.columns:
        return df["medicalspecialty_norm"].astype(str)
    if "medicalspecialty_first" in df.columns:
        return df["medicalspecialty_first"].astype(str)
    if "medicalspecialty" in df.columns:
        return df["medicalspecialty"].astype(str).str.split(";").str[0].str.strip()
    raise ValueError("Nenhuma coluna de especialidade conhecida encontrada.")


def _primary_text_values(df: pd.DataFrame) -> pd.Series:
    tc = [c for c in default_text_columns() if c in df.columns]
    if not tc:
        return pd.Series([""] * len(df), index=df.index, dtype=object)

    def _row_text(row: pd.Series) -> str:
        vals = [row[c] if pd.notna(row[c]) else "" for c in tc]
        return normalize_clinical_text(*vals)

    return df.apply(_row_text, axis=1)


def _primary_text_len(df: pd.DataFrame) -> pd.Series:
    return _primary_text_values(df).str.len()


def _ciap_stats_from_text_series(txt: pd.Series) -> dict[str, Any]:
    """Estatisticas de deteccao CIAP/CID a partir de strings ja normalizadas."""
    ext_series = txt.map(lambda t: extract_text_codes(t if isinstance(t, str) else ""))
    n_ciap = ext_series.map(lambda e: len(e.ciap))
    n_cid = ext_series.map(lambda e: len(e.cid10))
    mask_nonempty = txt.str.len() > 0
    denom = int(mask_nonempty.sum()) or 1
    return {
        "rows_with_nonempty_text": int(mask_nonempty.sum()),
        "pct_rows_with_nonempty_text": float(mask_nonempty.mean()),
        "pct_nonempty_text_with_any_ciap": float((n_ciap > 0)[mask_nonempty].mean()),
        "mean_ciap_codes_per_nonempty_text_row": float(n_ciap[mask_nonempty].mean()),
        "p90_ciap_codes_per_nonempty_text_row": float(np.percentile(n_ciap[mask_nonempty], 90)),
        "pct_nonempty_text_with_any_cid10": float((n_cid > 0)[mask_nonempty].mean()),
        "mean_cid10_codes_per_nonempty_text_row": float(n_cid[mask_nonempty].mean()),
    }


def _ciap_stats_from_code_dict(tbl: pd.DataFrame) -> dict[str, Any]:
    """Conta chaves ciap_* positivas no code_dict do pipeline."""
    if "code_dict" not in tbl.columns or len(tbl) == 0:
        return {
            "rows": 0,
            "pct_rows_with_any_ciap": np.nan,
            "mean_ciap_features_active": np.nan,
        }
    counts: list[int] = []
    for d in tbl["code_dict"].tolist():
        if not isinstance(d, dict):
            counts.append(0)
            continue
        counts.append(sum(1 for k, v in d.items() if str(k).startswith("ciap_") and float(v) > 0))
    arr = np.asarray(counts, dtype=int)
    return {
        "rows": int(len(tbl)),
        "pct_rows_with_any_ciap": float((arr > 0).mean()) if len(arr) else np.nan,
        "mean_ciap_features_active": float(arr.mean()) if len(arr) else np.nan,
        "p90_ciap_features_active": float(np.percentile(arr, 90)) if len(arr) else np.nan,
    }


def summarize_raw_csv(name: str, path: Path) -> dict[str, Any]:
    """Resumo sobre o arquivo bruto (sem filtro de modelagem)."""
    if not path.is_file():
        return {"dataset": name, "cohort": "raw_file", "path": str(path), "error": "file_not_found"}

    df = pd.read_csv(path, low_memory=False, encoding="utf-8", encoding_errors="replace")
    ts = pd.to_datetime(df.get("registration_datetime"), errors="coerce", utc=True)

    try:
        lab = _label_series(df)
        vc = lab[lab.str.strip().ne("") & lab.ne("nan")].value_counts()
        ent = _entropy(vc.values.astype(float))
        top1_share = float(vc.iloc[0] / vc.sum()) if len(vc) else np.nan
        n_spec = int(vc.shape[0])
    except Exception:
        ent, top1_share, n_spec = np.nan, np.nan, 0

    out: dict[str, Any] = {
        "dataset": name,
        "cohort": "raw_file",
        "path": str(path.relative_to(REPO)) if str(path).startswith(str(REPO)) else str(path),
        "rows_file": int(len(df)),
        "registration_datetime_min": str(ts.min()),
        "registration_datetime_max": str(ts.max()),
        "registration_datetime_na_rate": float(ts.isna().mean()),
        "n_distinct_specialties_raw": n_spec,
        "label_entropy_natural_raw": ent,
        "top1_class_share_raw": top1_share,
    }

    if "patient_id" in df.columns:
        pid = df["patient_id"].dropna().astype(str)
        out["n_distinct_patients"] = int(pid.nunique())
        out["rows_per_patient_mean"] = float(len(pid) / max(pid.nunique(), 1))
    else:
        out["n_distinct_patients"] = None
        out["rows_per_patient_mean"] = None

    tl = _primary_text_len(df)
    out["primary_text_len_chars_p50"] = float(np.percentile(tl, 50))
    out["primary_text_len_chars_p90"] = float(np.percentile(tl, 90))
    out["primary_text_len_chars_mean"] = float(tl.mean())
    out["primary_text_empty_rate"] = float((tl <= 0).mean())

    if "status_normalized" in df.columns:
        out["share_status_completed"] = float((df["status_normalized"].astype(str) == "completed").mean())
    else:
        out["share_status_completed"] = None

    return out


def ciap_metrics_pair(name: str, path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Retorna (metricas_raw_text, metricas_modeling) para um dataset."""
    rel = str(path.relative_to(REPO)) if str(path).startswith(str(REPO)) else str(path)
    if not path.is_file():
        err = {"dataset": name, "path": rel, "error": "file_not_found"}
        return err, err

    df = pd.read_csv(path, low_memory=False, encoding="utf-8", encoding_errors="replace")

    txt = _primary_text_values(df)
    raw_ciap = _ciap_stats_from_text_series(txt)
    raw_row: dict[str, Any] = {
        "dataset": name,
        "path": rel,
        **raw_ciap,
        "note": "Gestao/qualidade: qualquer status; texto = mesma concatenacao do pipeline.",
    }

    try:
        tbl = build_classification_table(
            df,
            target_mode="single",
            status="completed",
            min_label_count=5,
            with_code_dict=True,
            include_cid10=False,
            normalize_specialties=True,
            split_unspecified_neurology=False,
        )
        pipe_ciap = _ciap_stats_from_code_dict(tbl)
        txt_m = tbl["primary_text"].astype(str)
        raw_on_modeling = _ciap_stats_from_text_series(txt_m)
        model_row: dict[str, Any] = {
            "dataset": name,
            "path": rel,
            "rows_after_pipeline_filters": pipe_ciap["rows"],
            "pct_rows_with_any_ciap_code_dict": pipe_ciap["pct_rows_with_any_ciap"],
            "mean_ciap_active_code_dict": pipe_ciap["mean_ciap_features_active"],
            "p90_ciap_active_code_dict": pipe_ciap["p90_ciap_features_active"],
            "pct_nonempty_text_with_any_ciap_recheck_on_cohort": raw_on_modeling[
                "pct_nonempty_text_with_any_ciap"
            ],
            "note": "Coorte shadow-like: completed, min_label_count=5, CIAP via code_dict (extract no primary_text).",
        }
    except Exception as e:
        model_row = {"dataset": name, "path": rel, "error": str(e)}

    return raw_row, model_row


def specialty_topk_table(df: pd.DataFrame, k: int = 15) -> pd.DataFrame:
    lab = _label_series(df)
    vc = lab[lab.str.strip().ne("") & lab.ne("nan")].value_counts()
    top = vc.head(k).rename("count").reset_index()
    top.columns = ["specialty", "count"]
    top["share"] = top["count"] / top["count"].sum()
    return top


def chi_square_topk(full: pd.DataFrame, stable: pd.DataFrame, k: int = 12) -> dict[str, Any]:
    a = _label_series(full)
    b = _label_series(stable)
    top_labels = set(a.value_counts().head(k).index.tolist()) | set(b.value_counts().head(k).index.tolist())
    a2 = a.where(a.isin(top_labels), other="Other")
    b2 = b.where(b.isin(top_labels), other="Other")
    all_labs = sorted(set(a2.unique()) | set(b2.unique()))
    ct_a = a2.value_counts().reindex(all_labs, fill_value=0)
    ct_b = b2.value_counts().reindex(all_labs, fill_value=0)
    table = np.vstack([ct_a.values, ct_b.values])
    try:
        from scipy.stats import chi2_contingency

        chi2, p, dof, _ = chi2_contingency(table)
        return {
            "chi2": float(chi2),
            "p_value": float(p),
            "dof": int(dof),
            "topk": k,
            "note": "H0: distribuicoes de rotulo iguais entre os dois arquivos (aprox.; top-k colapsado em Other).",
        }
    except Exception as e:
        return {"error": str(e)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=["full", "stable", "v1cut"],
        choices=list(DEFAULT_PATHS.keys()),
        help="Subconjuntos v2 a resumir.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
        help="Diretorio de saida.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = []
    ciap_raw: list[dict[str, Any]] = []
    ciap_model: list[dict[str, Any]] = []
    for key in args.datasets:
        p = DEFAULT_PATHS[key]
        raw_rows.append(summarize_raw_csv(key, p))
        r1, r2 = ciap_metrics_pair(key, p)
        ciap_raw.append(r1)
        ciap_model.append(r2)

    summary = pd.DataFrame(raw_rows)
    summary_path = args.out_dir / "supplement_dataset_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8")
    print("--- Resumo arquivo bruto ---")
    print(summary.to_string(index=False))
    print(f"Wrote {summary_path}")

    pd.DataFrame(ciap_raw).to_csv(args.out_dir / "supplement_ciap_raw_text.csv", index=False, encoding="utf-8")
    pd.DataFrame(ciap_model).to_csv(
        args.out_dir / "supplement_ciap_modeling_shadow_like.csv", index=False, encoding="utf-8"
    )
    print("\n--- CIAP: texto bruto (gestao) ---")
    print(pd.DataFrame(ciap_raw).to_string(index=False))
    print("\n--- CIAP: coorte modeling (shadow-like) ---")
    print(pd.DataFrame(ciap_model).to_string(index=False))
    print(f"Wrote {args.out_dir / 'supplement_ciap_raw_text.csv'}")
    print(f"Wrote {args.out_dir / 'supplement_ciap_modeling_shadow_like.csv'}")

    extra: dict[str, Any] = {"per_dataset_top_specialties": {}}
    if "full" in args.datasets and DEFAULT_PATHS["full"].is_file():
        df_f = pd.read_csv(DEFAULT_PATHS["full"], low_memory=False, encoding="utf-8", encoding_errors="replace")
        extra["per_dataset_top_specialties"]["full"] = specialty_topk_table(df_f).to_dict(orient="records")
        specialty_topk_table(df_f).to_csv(args.out_dir / "supplement_top_specialties_full.csv", index=False)
    if "stable" in args.datasets and DEFAULT_PATHS["stable"].is_file():
        df_s = pd.read_csv(DEFAULT_PATHS["stable"], low_memory=False, encoding="utf-8", encoding_errors="replace")
        extra["per_dataset_top_specialties"]["stable"] = specialty_topk_table(df_s).to_dict(orient="records")
        specialty_topk_table(df_s).to_csv(args.out_dir / "supplement_top_specialties_stable.csv", index=False)

    if (
        "full" in args.datasets
        and "stable" in args.datasets
        and DEFAULT_PATHS["full"].is_file()
        and DEFAULT_PATHS["stable"].is_file()
    ):
        df_f = pd.read_csv(DEFAULT_PATHS["full"], low_memory=False, encoding="utf-8", encoding_errors="replace")
        df_s = pd.read_csv(DEFAULT_PATHS["stable"], low_memory=False, encoding="utf-8", encoding_errors="replace")
        extra["chi2_specialty_full_vs_stable_internal"] = chi_square_topk(df_f, df_s)

    extra["ideas_future_metrics"] = [
        "Taxa de multilabel (medicalspecialty com mais de uma entrada) se relevante ao negocio.",
        "Serie temporal: % CIAP detectado por mes (drift de codificacao clinica).",
        "Entropia de rotulo por mes (estabilidade da demanda).",
        "Taxa de fallback / confianca media se ligar EDA a experimentos shadow por janela temporal.",
    ]

    json_path = args.out_dir / "supplement_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary_raw_file": raw_rows,
                "ciap_raw_text_cohort": ciap_raw,
                "ciap_modeling_shadow_like_cohort": ciap_model,
                "extras": extra,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
