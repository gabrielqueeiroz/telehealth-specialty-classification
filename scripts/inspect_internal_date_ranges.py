"""Imprime min/max de registration_datetime nos CSVs em teleconsultations/internal/."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
BASE = REPO / "teleconsultations" / "internal"
FILES = [
    "teleconsultations_internal.csv",
    "teleconsultations_internal_v2.csv",
    "teleconsultations_internal_v2_stable_2025_01.csv",
    "teleconsultations_internal_v1_stable_2025_01.csv",
]


def main() -> None:
    for fn in FILES:
        p = BASE / fn
        if not p.is_file():
            print(f"{fn}\tMISSING")
            continue
        df = pd.read_csv(p, usecols=["registration_datetime"], low_memory=False)
        t = pd.to_datetime(df["registration_datetime"], errors="coerce", utc=True)
        print(
            f"{fn}\trows={len(df)}\tmin={t.min()}\tmax={t.max()}\tna={int(t.isna().sum())}"
        )


if __name__ == "__main__":
    main()
