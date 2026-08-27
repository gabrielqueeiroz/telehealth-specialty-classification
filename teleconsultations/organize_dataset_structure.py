"""Organiza e cataloga datasets para rastreabilidade de experimentos."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _profile_csv(path: Path) -> dict[str, Any]:
    df = pd.read_csv(path, low_memory=False, encoding="utf-8", encoding_errors="replace")
    return {
        "path": str(path),
        "rows": int(len(df)),
        "columns_count": int(len(df.columns)),
        "columns": df.columns.astype(str).tolist(),
        "sha256": _sha256(path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--legacy-teleconsultations",
        type=Path,
        default=Path("teleconsultations/internal/teleconsultations_internal.csv"),
    )
    parser.add_argument(
        "--snapshot-patients",
        type=Path,
        default=Path("data/internal/patients_internal.csv"),
    )
    parser.add_argument(
        "--snapshot-units",
        type=Path,
        default=Path("data/internal/units_internal.csv"),
    )
    parser.add_argument(
        "--snapshot-contributors",
        type=Path,
        default=Path("data/internal/contributors_internal.csv"),
    )
    parser.add_argument(
        "--snapshot-medical-specialties",
        type=Path,
        default=Path("data/internal/medicalSpecialties_internal.csv"),
    )
    parser.add_argument(
        "--catalog-dir",
        type=Path,
        default=Path("datasets/catalog"),
    )
    parser.add_argument(
        "--catalog-name",
        type=str,
        default=datetime.now(timezone.utc).strftime("%Y-%m-%d_snapshot"),
    )
    args = parser.parse_args()

    datasets = {
        "legacy_experiments_teleconsultations": args.legacy_teleconsultations,
        "firestore_snapshot_patients": args.snapshot_patients,
        "firestore_snapshot_units": args.snapshot_units,
        "firestore_snapshot_contributors": args.snapshot_contributors,
        "firestore_snapshot_medical_specialties": args.snapshot_medical_specialties,
    }

    missing = [name for name, p in datasets.items() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Arquivos ausentes para catalogação: {missing}")

    out_dir = args.catalog_dir / args.catalog_name
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    summary_path = out_dir / "README.md"

    profiled = {name: _profile_csv(path) for name, path in datasets.items()}
    payload = {
        "catalog_name": args.catalog_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": profiled,
    }
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# Dataset Catalog `{args.catalog_name}`",
        "",
        "## Entradas registradas",
    ]
    for name, prof in profiled.items():
        lines.extend(
            [
                f"- `{name}`",
                f"  - path: `{prof['path']}`",
                f"  - rows: {prof['rows']}",
                f"  - columns: {prof['columns_count']}",
                f"  - sha256: `{prof['sha256']}`",
            ]
        )
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Catalog criado em: {out_dir}")
    print(f"- Manifest: {manifest_path}")
    print(f"- Resumo: {summary_path}")


if __name__ == "__main__":
    main()

