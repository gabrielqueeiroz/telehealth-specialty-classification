"""Reagrega summaries de todos os modelos e regenera LaTeX, figuras e RESUMO."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts.run_slm_benchmark_v2_stable import (  # noqa: E402
    write_latex_table,
    write_plots,
    write_text_summary,
)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    out = args.run_dir
    by_model = out / "by_model"
    parts = [
        pd.read_csv(p / "summary_model.csv")
        for p in sorted(by_model.iterdir())
        if (p / "summary_model.csv").is_file()
    ]
    if not parts:
        raise SystemExit(f"Nenhum summary_model.csv em {by_model}")
    df = pd.concat(parts, ignore_index=True)
    df = df.sort_values(
        ["valid_json_rate", "consistency_jaccard_mean", "hallucination_rate"],
        ascending=[False, False, True],
    )
    df.to_csv(out / "aggregate_summary.csv", index=False)
    meta = json.loads((out / "benchmark_meta.json").read_text(encoding="utf-8"))
    write_latex_table(df, out / "tabela_resumo_benchmark.tex")
    write_plots(df, out / "figures")
    write_text_summary(df, meta, out / "RESUMO_BENCHMARK.md")
    print(f"[ok] {len(df)} modelos -> {out}")


if __name__ == "__main__":
    main()
