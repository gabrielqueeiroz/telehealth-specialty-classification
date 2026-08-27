"""Concatenate Zotero CSV exports with cluster labels and deduplication."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ESCRITA_DIR = ROOT / "escrita"
NOVOS_DIR = ESCRITA_DIR / "novos"
OUT_CSV = ESCRITA_DIR / "escrita_consolidado.csv"
OUT_SUMMARY = ESCRITA_DIR / "escrita_consolidado_summary.json"


def _split_clusters(value: str) -> list[str]:
    return [part.strip() for part in str(value).split(";") if part.strip()]


def _merge_cluster_values(values: pd.Series) -> str:
    merged: set[str] = set()
    for value in values:
        merged.update(_split_clusters(value))
    return ";".join(sorted(merged))


def _merge_clusters(group: pd.DataFrame) -> pd.Series:
    row = group.iloc[0].copy()
    row["cluster"] = _merge_cluster_values(group["cluster"])
    return row


def _load_with_cluster(path: Path, cluster: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "cluster" not in df.columns:
        df.insert(0, "cluster", cluster)
    return df


def _deduplicate(combined: pd.DataFrame) -> pd.DataFrame:
    combined = (
        combined.groupby("Key", as_index=False)
        .apply(_merge_clusters, include_groups=False)
        .reset_index(drop=True)
    )

    has_doi = combined["DOI"].str.strip() != ""
    with_doi = combined[has_doi].copy()
    without_doi = combined[~has_doi].copy()

    if not with_doi.empty:
        with_doi = (
            with_doi.groupby("DOI", as_index=False)
            .apply(_merge_clusters, include_groups=False)
            .reset_index(drop=True)
        )

    out = pd.concat([with_doi, without_doi], ignore_index=True)
    cols = ["cluster"] + [c for c in out.columns if c != "cluster"]
    return out[cols]


def _collect_from_raw_escrita() -> tuple[pd.DataFrame, dict[str, int]]:
    frames: list[pd.DataFrame] = []
    per_file: dict[str, int] = {}
    for path in sorted(ESCRITA_DIR.glob("*.csv")):
        if path.name.startswith("escrita_consolidado"):
            continue
        df = _load_with_cluster(path, path.stem)
        frames.append(df)
        per_file[path.name] = len(df)
    if not frames:
        raise SystemExit(f"No CSV files found in {ESCRITA_DIR}")
    return pd.concat(frames, ignore_index=True), per_file


def _collect_from_consolidado_and_novos() -> tuple[pd.DataFrame, dict[str, int]]:
    per_file: dict[str, int] = {}
    frames: list[pd.DataFrame] = []

    if not OUT_CSV.is_file():
        raise SystemExit(f"Missing base file: {OUT_CSV}")

    base = pd.read_csv(OUT_CSV, dtype=str, keep_default_na=False)
    frames.append(base)
    per_file[OUT_CSV.name] = len(base)

    if not NOVOS_DIR.is_dir():
        raise SystemExit(f"Missing directory: {NOVOS_DIR}")

    for path in sorted(NOVOS_DIR.glob("*.csv")):
        df = _load_with_cluster(path, path.stem)
        frames.append(df)
        per_file[f"novos/{path.name}"] = len(df)

    if len(frames) == 1:
        raise SystemExit(f"No CSV files found in {NOVOS_DIR}")

    return pd.concat(frames, ignore_index=True), per_file


def _all_cluster_names(per_file: dict[str, int]) -> list[str]:
    names: set[str] = set()
    for name in per_file:
        if name == OUT_CSV.name:
            for value in pd.read_csv(OUT_CSV, dtype=str, usecols=["cluster"])["cluster"]:
                names.update(_split_clusters(value))
            continue
        if name.startswith("novos/"):
            names.add(Path(name).stem)
            continue
        names.add(Path(name).stem)
    return sorted(names)


def export_resumo() -> Path:
    if not OUT_CSV.is_file():
        raise SystemExit(f"Missing base file: {OUT_CSV}")
    resumo_path = ESCRITA_DIR / "escrita_consolidado_resumo.csv"
    df = pd.read_csv(OUT_CSV, dtype=str, usecols=["cluster", "Publication Year", "Title"])
    df = df.rename(columns={"Publication Year": "ano", "Title": "titulo"})
    df = df[["cluster", "ano", "titulo"]].sort_values(
        ["cluster", "ano", "titulo"], na_position="last"
    )
    df.to_csv(resumo_path, index=False, encoding="utf-8-sig")
    return resumo_path


    combined: pd.DataFrame,
    per_file: dict[str, int],
    n_before: int,
    n_after: int,
    source: str,
) -> dict:
    cluster_names = _all_cluster_names(per_file)
    per_cluster = {
        name: int(combined["cluster"].apply(lambda x: name in _split_clusters(x)).sum())
        for name in cluster_names
    }
    return {
        "source_mode": source,
        "input_files": per_file,
        "rows_before_dedup": n_before,
        "rows_after_dedup": n_after,
        "rows_removed": n_before - n_after,
        "multi_cluster_rows": int(combined["cluster"].str.contains(";", regex=False).sum()),
        "clusters": sorted(cluster_names),
        "per_cluster_membership": per_cluster,
        "output": str(OUT_CSV.relative_to(ROOT)),
    }


def consolidate_raw() -> None:
    combined, per_file = _collect_from_raw_escrita()
    n_before = len(combined)
    combined = _deduplicate(combined)
    combined.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    resumo_path = export_resumo()
    summary = _build_summary(combined, per_file, n_before, len(combined), "raw_escrita")
    summary["resumo_output"] = str(resumo_path.relative_to(ROOT))
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def consolidate_with_novos() -> None:
    combined, per_file = _collect_from_consolidado_and_novos()
    n_before = len(combined)
    combined = _deduplicate(combined)
    combined.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    resumo_path = export_resumo()
    summary = _build_summary(combined, per_file, n_before, len(combined), "consolidado_plus_novos")
    summary["resumo_output"] = str(resumo_path.relative_to(ROOT))
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Consolidate escrita Zotero CSVs.")
    parser.add_argument(
        "--mode",
        choices=("novos", "raw"),
        default="novos",
        help="novos = escrita_consolidado.csv + escrita/novos/*.csv; raw = escrita/*.csv only",
    )
    parser.add_argument(
        "--export-resumo-only",
        action="store_true",
        help="Only export escrita_consolidado_resumo.csv from escrita_consolidado.csv",
    )
    args = parser.parse_args()
    if args.export_resumo_only:
        path = export_resumo()
        print(json.dumps({"resumo_output": str(path.relative_to(ROOT)), "rows": len(pd.read_csv(path))}, ensure_ascii=False))
        return
    if args.mode == "raw":
        consolidate_raw()
    else:
        consolidate_with_novos()


if __name__ == "__main__":
    main()
