from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = REPO_ROOT / "teleconsultations" / "processed" / "experiments"
OUT_CSV = REPO_ROOT / "docs" / "TABELA_MESTRA_EXPERIMENTOS_METRICAS.csv"
OUT_MD = REPO_ROOT / "docs" / "TABELA_MESTRA_EXPERIMENTOS_METRICAS.md"


def _short_name(metrics_path: Path) -> str:
    rel = metrics_path.relative_to(EXPERIMENTS_DIR)
    parent = rel.parent.as_posix()
    stem = metrics_path.stem
    return f"{parent}/{stem}" if parent != "." else stem


def main() -> None:
    rows: list[dict] = []
    files = sorted(EXPERIMENTS_DIR.rglob("*metrics.json"))
    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        row: dict = {"experiment_file": _short_name(path)}
        row.update(payload)
        rows.append(row)

    if not rows:
        raise RuntimeError("Nenhum arquivo de metricas encontrado.")

    df = pd.DataFrame(rows)
    preferred = [
        "experiment_file",
        "experiment_id",
        "mode",
        "validation_mode",
        "base_model",
        "lora_enabled",
        "n_samples",
        "n_train",
        "n_test",
        "n_eval",
        "n_classes",
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "top3_accuracy",
        "cohen_kappa",
        "brier_score",
        "critical_recall_macro",
        "fallback_rate",
        "fallback_count",
        "latency_p50_ms",
        "latency_p95_ms",
    ]
    cols = [c for c in preferred if c in df.columns] + [c for c in df.columns if c not in preferred]
    df = df[cols].sort_values(by=["experiment_file"]).reset_index(drop=True)

    OUT_CSV.write_text(df.to_csv(index=False, encoding="utf-8"), encoding="utf-8")
    md = "# Tabela mestra de metricas dos experimentos\n\n"
    md += f"- Total de experimentos: **{len(df)}**\n"
    md += f"- Fonte: `{EXPERIMENTS_DIR.as_posix()}`\n\n"
    md += _to_markdown_table(df)
    OUT_MD.write_text(md, encoding="utf-8")

    print(f"Saved CSV: {OUT_CSV}")
    print(f"Saved MD:  {OUT_MD}")
    print(f"Rows: {len(df)}")


def _to_markdown_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns.tolist()]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows: list[str] = []
    for _, row in df.iterrows():
        vals: list[str] = []
        for c in cols:
            v = row[c]
            if isinstance(v, float) and pd.isna(v):
                vals.append("")
            else:
                s = str(v).replace("\n", " ").replace("|", "\\|")
                vals.append(s)
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *rows])


if __name__ == "__main__":
    main()
