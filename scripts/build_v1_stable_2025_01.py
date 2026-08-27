"""Gera CSV v1 com recorte temporal parametrizavel em UTC."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "teleconsultations" / "internal" / "teleconsultations_internal.csv"
DEFAULT_OUT = REPO / "teleconsultations" / "internal" / "teleconsultations_internal_v1_stable_2025_01.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2025-01-01", help="Data inicial inclusiva (YYYY-MM-DD).")
    parser.add_argument("--end", default=None, help="Data final inclusiva (YYYY-MM-DD).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="CSV de saida.")
    args = parser.parse_args()

    df = pd.read_csv(SRC, low_memory=False, encoding="utf-8", encoding_errors="replace")
    ts = pd.to_datetime(df["registration_datetime"], errors="coerce", utc=True)
    start_ts = pd.Timestamp(args.start, tz="UTC")
    mask = ts >= start_ts
    end_label = "open_end"
    if args.end:
        # Data final inclusiva ate o fim do dia em UTC.
        end_ts = pd.Timestamp(args.end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        mask = mask & (ts <= end_ts)
        end_label = args.end
    sub = df.loc[mask].copy()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.out, index=False, encoding="utf-8")
    print(
        f"rows_total={len(df)} rows_subset={len(sub)} "
        f"window=[{args.start}..{end_label}] -> {args.out}"
    )


if __name__ == "__main__":
    main()
