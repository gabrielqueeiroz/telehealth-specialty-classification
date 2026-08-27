"""Export consolidated CNES + unit names from internal snapshots."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "teleconsultations/processed/eda_v2/unidades_cnes_snapshot.csv"


def _add(
    frames: list[pd.DataFrame],
    df: pd.DataFrame,
    cnes_col: str,
    name_col: str,
    source: str,
    id_col: str | None = None,
) -> None:
    cols = [cnes_col, name_col] + ([id_col] if id_col else [])
    sub = df[cols].copy()
    sub.columns = ["cnes", "unit_name"] + (["unit_id"] if id_col else [])
    sub["source"] = source
    sub["cnes"] = pd.to_numeric(sub["cnes"], errors="coerce")
    sub = sub[sub["cnes"].notna() & sub["cnes"].ne(0)]
    frames.append(sub)


def _pick_name(names: pd.Series) -> str:
    valid = [x for x in names.astype(str).str.strip() if x and x.lower() != "nan"]
    return max(valid, key=len) if valid else ""


def main() -> None:
    frames: list[pd.DataFrame] = []

    th = pd.read_csv(
        ROOT / "teleconsultations/internal/teleconsultations_internal.csv",
        low_memory=False,
    )
    _add(frames, th, "telehealthunit_cnes", "telehealthunit_name", "teleconsultations", "telehealthunit_id")

    contributors = pd.read_csv(ROOT / "data/internal/contributors_internal.csv")
    _add(frames, contributors, "telehealthunit_cnes", "telehealthunit_name", "contributors", "telehealthunit_id")

    units = pd.read_csv(ROOT / "data/internal/units_internal.csv")
    _add(frames, units, "unitreference_cnes", "unitreference_name", "units_reference", "unitreference_id")

    all_df = pd.concat(frames, ignore_index=True)
    all_df["unit_name"] = all_df["unit_name"].astype(str).str.strip()

    summary = (
        all_df.groupby("cnes", as_index=False)
        .agg(
            unit_name=("unit_name", _pick_name),
            n_name_variants=("unit_name", "nunique"),
            name_variants=("unit_name", lambda s: " | ".join(sorted(set(s)))),
            n_telehealthunit_ids=("unit_id", "nunique"),
            sources=("source", lambda s: ", ".join(sorted(set(s)))),
        )
        .sort_values("unit_name", key=lambda s: s.str.upper())
    )
    summary["cnes"] = summary["cnes"].astype("Int64")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(summary)} units to {OUT}")


if __name__ == "__main__":
    main()
