"""
Auditoria de elegibilidade para coorte LoRA (random holdout estratificado).

Criterios default:
- Elegibilidade: n >= 30 por classe
- Treino: 25 amostras/classe (aleatorio); restante vai para teste

Uso:
  python scripts/analyze_cohort_cap30_eligibility.py
  python scripts/analyze_cohort_cap30_eligibility.py --train-per-class 25 --min-class-n 30
  python scripts/analyze_cohort_cap30_eligibility.py --month 2026-05
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from teleconsultations.dataset import build_classification_table, load_internal  # noqa: E402

DEFAULT_OUT = (
    REPO
    / "teleconsultations"
    / "processed"
    / "experiments"
    / "cohort_cap30_audit"
)


def _load_table(
    *,
    internal_csv: Path | None,
    cohort_start: str | None,
    min_label_count: int,
) -> pd.DataFrame:
    if internal_csv and internal_csv.is_file():
        path = internal_csv
    else:
        path = None
        for candidate in (
            REPO / "teleconsultations" / "internal" / "teleconsultations_internal.csv",
            REPO / "data" / "internal" / "teleconsultations_internal.csv",
        ):
            if candidate.is_file():
                path = candidate
                break
        if path is None:
            raise FileNotFoundError("Nao foi encontrado teleconsultations_internal.csv")
    df = build_classification_table(
        load_internal(path, prefer_parquet=False),
        target_mode="single",
        status="completed",
        min_label_count=min_label_count,
        with_code_dict=False,
        include_cid10=False,
        normalize_specialties=True,
        split_unspecified_neurology=True,
    )
    ts = pd.to_datetime(df["registration_datetime"], errors="coerce", utc=True)
    df = df.assign(_ts=ts).dropna(subset=["_ts"])
    if cohort_start:
        start = pd.Timestamp(cohort_start, tz="UTC")
        df = df[df["_ts"] >= start].copy()
    return df


def _month_mask(df: pd.DataFrame, month: str) -> pd.Series:
    start = pd.Timestamp(f"{month}-01", tz="UTC")
    end = start + pd.offsets.MonthBegin(1)
    return (df["_ts"] >= start) & (df["_ts"] < end)


def analyze(
    df: pd.DataFrame,
    *,
    train_per_class: int,
    min_class_n: int,
    month: str | None,
) -> dict:
    dist = df["specialty_label"].astype(str).value_counts().sort_values()
    rows = []
    for label, n in dist.items():
        n_int = int(n)
        elegivel = n_int >= min_class_n
        n_treino = train_per_class if elegivel else 0
        n_teste = max(0, n_int - train_per_class) if elegivel else 0
        if elegivel:
            tier = "elegivel"
            note = f"Treino {train_per_class}; teste {n_teste} (random holdout)"
        elif n_int >= min_class_n // 2:
            tier = "nao_elegivel_proximo"
            note = f"Apenas {n_int} casos; falta {min_class_n - n_int} para elegibilidade"
        else:
            tier = "nao_elegivel_rara"
            note = f"Apenas {n_int} casos; excluida da coorte"
        rows.append(
            {
                "specialty_label": label,
                "n_total": n_int,
                "min_class_n": min_class_n,
                "train_per_class": train_per_class,
                "n_treino": n_treino,
                "n_teste": n_teste,
                "elegivel": elegivel,
                "tier": tier,
                "nota": note,
            }
        )
    audit_df = pd.DataFrame(rows).sort_values(["elegivel", "n_total"], ascending=[False, False])

    month_stats = {}
    if month:
        m = _month_mask(df, month)
        month_df = df.loc[m]
        month_stats = {
            "month": month,
            "n_novos_mes": int(len(month_df)),
            "por_especialidade": month_df["specialty_label"].astype(str).value_counts().to_dict(),
        }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_total": int(len(df)),
        "n_classes": int(dist.shape[0]),
        "train_per_class": train_per_class,
        "min_class_n": min_class_n,
        "n_elegivel": int(audit_df["elegivel"].sum()),
        "n_nao_elegivel": int((~audit_df["elegivel"]).sum()),
        "train_rows_total": int(audit_df["n_treino"].sum()),
        "test_rows_total": int(audit_df["n_teste"].sum()),
        "month_stats": month_stats,
        "audit_df": audit_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-per-class", type=int, default=25)
    parser.add_argument("--min-class-n", type=int, default=30)
    parser.add_argument("--internal-csv", type=Path, default=None)
    parser.add_argument("--min-label-count", type=int, default=5)
    parser.add_argument("--cohort-start", type=str, default="2025-01-01")
    parser.add_argument("--month", type=str, default=datetime.now(timezone.utc).strftime("%Y-%m"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if args.train_per_class >= args.min_class_n:
        raise ValueError(
            f"train_per_class ({args.train_per_class}) deve ser < min_class_n ({args.min_class_n})"
        )

    df = _load_table(
        internal_csv=args.internal_csv,
        cohort_start=args.cohort_start,
        min_label_count=args.min_label_count,
    )
    result = analyze(
        df,
        train_per_class=args.train_per_class,
        min_class_n=args.min_class_n,
        month=args.month,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = out_dir / f"audit_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    audit_df = result.pop("audit_df")
    audit_df.to_csv(run_dir / "cohort_eligibility_by_class.csv", index=False, encoding="utf-8")

    if result["month_stats"]:
        month_rows = [
            {"specialty_label": k, "n_mes": v}
            for k, v in result["month_stats"]["por_especialidade"].items()
        ]
        if month_rows:
            pd.DataFrame(month_rows).sort_values("n_mes", ascending=False).to_csv(
                run_dir / f"novos_{args.month.replace('-', '')}_by_class.csv",
                index=False,
                encoding="utf-8",
            )

    meta = {k: v for k, v in result.items() if k != "month_stats"}
    meta["month_stats"] = result["month_stats"]
    meta["cohort_start"] = args.cohort_start
    meta["min_label_count"] = args.min_label_count
    meta["output_files"] = {
        "eligibility_csv": str(run_dir / "cohort_eligibility_by_class.csv"),
    }
    (run_dir / "audit_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[ok] Coorte analisada: n={meta['n_total']} classes={meta['n_classes']}")
    print(f"[ok] Elegiveis (n>={args.min_class_n}): {meta['n_elegivel']}")
    print(f"[ok] Nao elegiveis: {meta['n_nao_elegivel']}")
    print(f"[ok] Treino projetado: {meta['train_rows_total']} | Teste projetado: {meta['test_rows_total']}")
    if meta.get("month_stats"):
        print(f"[ok] Novos em {args.month}: {meta['month_stats']['n_novos_mes']}")
    print(f"[ok] Artefatos: {run_dir}")


if __name__ == "__main__":
    main()
