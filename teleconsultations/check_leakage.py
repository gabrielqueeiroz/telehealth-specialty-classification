"""CLI para checagem de leakage em dataset tabular."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from teleconsultations.leakage_guard import inspect_leakage, save_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV de entrada")
    parser.add_argument("--time-col", type=str, default="registration_datetime")
    parser.add_argument(
        "--report-output",
        type=Path,
        default=Path("teleconsultations/processed/leakage_report.json"),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Retorna erro (exit code 2) quando detectar risco de leakage.",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Arquivo inexistente: {args.input}")
    df = pd.read_csv(args.input, low_memory=False, encoding="utf-8", encoding_errors="replace")
    report = inspect_leakage(df, time_col=args.time_col)
    save_report(report, args.report_output)
    print(f"Leakage report salvo em: {args.report_output}")
    if report.notes:
        for n in report.notes:
            print(f"- {n}")
    if args.strict and not report.ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
