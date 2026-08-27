"""
Prepara pacote de dataset para compartilhamento com alunos.

Gera:
- dataset_full.csv
- train.csv / val.csv / test.csv
- dataset_card.md
- checksums.sha256

Uso:
  python teleconsultations/prepare_dataset_release.py --release-name 2026-04-refresh
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from teleconsultations.config import PROCESSED_DIR


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_input_columns(df: pd.DataFrame) -> None:
    required = {"primary_text", "code_json"}
    missing = [c for c in sorted(required) if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset sem colunas obrigatórias: {missing}")
    has_single = "specialty_label" in df.columns
    has_multi = "specialty_labels_json" in df.columns
    if not has_single and not has_multi:
        raise ValueError("Dataset sem rótulo: esperado specialty_label ou specialty_labels_json")


def _build_splits(
    df: pd.DataFrame,
    *,
    test_size: float,
    val_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if "specialty_label" in df.columns:
        stratify = df["specialty_label"].astype(str)
        train_idx, test_idx = train_test_split(
            df.index.values,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify,
        )
        train_pool = df.loc[train_idx]
        train_stratify = train_pool["specialty_label"].astype(str)
        val_frac_on_pool = val_size / (1.0 - test_size)
        train_idx2, val_idx = train_test_split(
            train_pool.index.values,
            test_size=val_frac_on_pool,
            random_state=random_state,
            stratify=train_stratify,
        )
        return df.loc[train_idx2].copy(), df.loc[val_idx].copy(), df.loc[test_idx].copy()

    # Multi-label fallback: split aleatório sem estratificação.
    train_idx, test_idx = train_test_split(
        df.index.values,
        test_size=test_size,
        random_state=random_state,
    )
    train_pool = df.loc[train_idx]
    val_frac_on_pool = val_size / (1.0 - test_size)
    train_idx2, val_idx = train_test_split(
        train_pool.index.values,
        test_size=val_frac_on_pool,
        random_state=random_state,
    )
    return df.loc[train_idx2].copy(), df.loc[val_idx].copy(), df.loc[test_idx].copy()


def _dataset_card_text(
    *,
    release_name: str,
    source_path: Path,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    export_df: pd.DataFrame,
    dropped_columns: list[str],
) -> str:
    label_col = "specialty_label" if "specialty_label" in export_df.columns else "specialty_labels_json"
    n_classes: int | None = None
    top_labels: dict[str, int] = {}
    if label_col == "specialty_label":
        counts = export_df[label_col].astype(str).value_counts()
        n_classes = int(len(counts))
        top_labels = {str(k): int(v) for k, v in counts.head(15).items()}
    text = [
        f"# Dataset Release: {release_name}",
        "",
        "## Origem",
        f"- Source file: `{source_path}`",
        f"- Linhas totais: {len(export_df)}",
        f"- Colunas: {', '.join(export_df.columns.astype(str).tolist())}",
        "",
        "## Split",
        f"- train: {len(train_df)}",
        f"- val: {len(val_df)}",
        f"- test: {len(test_df)}",
        "",
        "## Rotulagem",
        f"- label_col: `{label_col}`",
        f"- n_classes: {n_classes if n_classes is not None else 'n/a (multi-label)'}",
        "",
        "## Top labels (até 15)",
        "```json",
        json.dumps(top_labels, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Privacidade e compartilhamento",
        "- Este pacote remove `teleconsultation_id` e `registration_datetime` por padrão.",
        f"- Colunas removidas nesta release: {dropped_columns if dropped_columns else 'nenhuma'}",
        "- Revise manualmente se `primary_text` contém identificadores diretos antes do envio externo.",
    ]
    return "\n".join(text).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=PROCESSED_DIR / "teleconsultations_for_training.csv",
    )
    parser.add_argument(
        "--release-root",
        type=Path,
        default=PROCESSED_DIR / "releases",
    )
    parser.add_argument(
        "--release-name",
        type=str,
        required=True,
        help="Nome da release (ex: 2026-04-refresh)",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--keep-identifiers",
        action="store_true",
        help="Mantém teleconsultation_id e registration_datetime no pacote final.",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {args.input}")
    if args.test_size <= 0 or args.val_size <= 0 or args.test_size + args.val_size >= 0.9:
        raise ValueError("Use test_size e val_size > 0 e soma menor que 0.9.")

    df = pd.read_csv(args.input, low_memory=False, encoding="utf-8", encoding_errors="replace")
    _validate_input_columns(df)

    export_df = df.copy()
    dropped_columns: list[str] = []
    if not args.keep_identifiers:
        for c in ["teleconsultation_id", "registration_datetime"]:
            if c in export_df.columns:
                export_df = export_df.drop(columns=[c])
                dropped_columns.append(c)

    train_df, val_df, test_df = _build_splits(
        export_df,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.random_state,
    )

    out_dir = args.release_root / args.release_name
    out_dir.mkdir(parents=True, exist_ok=True)

    full_path = out_dir / "dataset_full.csv"
    train_path = out_dir / "train.csv"
    val_path = out_dir / "val.csv"
    test_path = out_dir / "test.csv"
    card_path = out_dir / "dataset_card.md"
    checksums_path = out_dir / "checksums.sha256"

    export_df.to_csv(full_path, index=False, encoding="utf-8")
    train_df.to_csv(train_path, index=False, encoding="utf-8")
    val_df.to_csv(val_path, index=False, encoding="utf-8")
    test_df.to_csv(test_path, index=False, encoding="utf-8")

    card = _dataset_card_text(
        release_name=args.release_name,
        source_path=args.input,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        export_df=export_df,
        dropped_columns=dropped_columns,
    )
    card_path.write_text(card, encoding="utf-8")

    files = [full_path, train_path, val_path, test_path, card_path]
    checksums_lines = [f"{_sha256(p)}  {p.name}" for p in files]
    checksums_path.write_text("\n".join(checksums_lines) + "\n", encoding="utf-8")

    print(f"Release criada em: {out_dir}")
    print(f"- dataset_full: {full_path}")
    print(f"- train/val/test: {train_path}, {val_path}, {test_path}")
    print(f"- dataset_card: {card_path}")
    print(f"- checksums: {checksums_path}")


if __name__ == "__main__":
    main()
