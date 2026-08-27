"""
Exporta tabela de classificação a partir do interno (especialidades reais + texto + códigos).

Substitui a versão antiga que mapeava para 6 classes grosseiras. Agora usa
`build_classification_table` (todas as especialidades filtradas por frequência).

Uso:
  python teleconsultations/prepare_real_dataset.py
  python teleconsultations/prepare_real_dataset.py --min-label-count 10
  python teleconsultations/prepare_real_dataset.py --target-mode multi --ciap-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from teleconsultations.config import PROCESSED_DIR
from teleconsultations.dataset import build_classification_table, load_internal
from teleconsultations.leakage_guard import inspect_leakage, save_report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--min-label-count", type=int, default=1)
    p.add_argument(
        "--input",
        type=Path,
        default=None,
        help="CSV/Parquet de entrada (se omitido, usa teleconsultations/internal padrão).",
    )
    p.add_argument("--target-mode", choices=["single", "multi"], default="single")
    p.add_argument(
        "--ciap-only",
        action="store_true",
        help="Extrai apenas códigos CIAP-2 no code_json (ignora CID-10).",
    )
    p.add_argument(
        "--split-unspecified-neurology",
        action="store_true",
        help='Converte "Neurologia" genérica em Adulto/Pediátrica por heurística textual.',
    )
    p.add_argument(
        "--output",
        type=Path,
        default=PROCESSED_DIR / "teleconsultations_for_training.csv",
        help="CSV UTF-8 (code_dict serializado em JSON na coluna code_json)",
    )
    p.add_argument(
        "--leakage-report-output",
        type=Path,
        default=PROCESSED_DIR / "leakage_report_prepare_real_dataset.json",
        help="Arquivo JSON de relatório de leakage.",
    )
    p.add_argument(
        "--strict-leakage-check",
        action="store_true",
        help="Falha a execução quando detectar risco de leakage.",
    )
    args = p.parse_args()

    df = build_classification_table(
        load_internal(path=args.input) if args.input else load_internal(),
        target_mode=args.target_mode,
        status="completed",
        min_label_count=args.min_label_count,
        with_code_dict=True,
        include_cid10=not args.ciap_only,
        normalize_specialties=True,
        split_unspecified_neurology=args.split_unspecified_neurology,
    )
    base_cols = ["teleconsultation_id", "primary_text", "registration_datetime", "status_normalized"]
    if args.target_mode == "single":
        label_cols = ["specialty_label"]
    else:
        label_cols = ["specialty_labels"]
    keep = [c for c in (base_cols + label_cols) if c in df.columns]
    out = df[keep + ["code_dict"]].copy()
    if "specialty_labels" in out.columns:
        out["specialty_labels_json"] = out["specialty_labels"].map(
            lambda x: json.dumps(x, ensure_ascii=False)
        )
        out = out.drop(columns=["specialty_labels"])
    out["code_json"] = out["code_dict"].map(lambda d: json.dumps(d, ensure_ascii=False))
    out = out.drop(columns=["code_dict"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8")
    leakage_report = inspect_leakage(
        out,
        used_feature_columns=["primary_text", "code_json"],
        time_col="registration_datetime",
    )
    save_report(leakage_report, args.leakage_report_output)
    if leakage_report.notes:
        print("Leakage guard:")
        for n in leakage_report.notes:
            print(f"- {n}")
    if args.strict_leakage_check and not leakage_report.ok:
        raise SystemExit("Leakage guard bloqueou a exportação (--strict-leakage-check).")

    print(f"Escrito: {args.output} ({len(out)} linhas)")
    label_name = "specialty_label" if "specialty_label" in out.columns else "specialty_labels_json"
    print(out[label_name].value_counts().head(12))


if __name__ == "__main__":
    main()
