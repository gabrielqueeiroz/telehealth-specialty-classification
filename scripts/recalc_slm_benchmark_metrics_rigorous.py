"""
Recalcula metricas agregadas do benchmark SLM v2-stable (criterios semanticos rigorosos).

Nao reroda inferencia — leitura de runs_detailed.csv por modelo.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DEFAULT_RUN_DIR = (
    REPO
    / "teleconsultations"
    / "processed"
    / "experiments"
    / "slm_benchmark_v2_stable_20260520_162846"
)


def _parse_code_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            pass
    return []


def _jaccard_nonempty(a: set[str], b: set[str]) -> float | None:
    """Jaccard rigoroso: [] vs [] nao e 1.0 — retorna None para excluir o par."""
    if not a and not b:
        return None
    if not a or not b:
        return 0.0
    u = a | b
    return len(a & b) / len(u) if u else None


def recalc_from_runs(runs_df: pd.DataFrame) -> dict[str, Any]:
    df = runs_df.copy()
    df["ciap_set"] = df["ciap_codes"].map(lambda x: set(_parse_code_list(x)))
    n = len(df)
    n_timeout = int((df["is_timeout_or_error"] > 0).sum())

    valid_json = df["valid_json"].astype(int) == 1
    parse_failure_rate = float((~valid_json).mean())
    valid_json_rate = float(valid_json.mean())

    has_field = df["has_required_field"].astype(int) == 1
    empty_response_rate = float(
        (valid_json & has_field & (df["ciap_set"].map(len) == 0)).mean()
    )

    # Pelo menos um CIAP valido pos-strict_ciap na inferencia
    has_semantic = valid_json & (df["ciap_set"].map(len) > 0)
    semantic_coverage_rate = float(has_semantic.mean())

    # Hallucination: somente JSON parseavel
    json_ok = df.loc[valid_json]
    n_json_ok = len(json_ok)

    def _rate_on_json_ok(mask: pd.Series) -> float | None:
        if n_json_ok == 0:
            return None
        return float(mask.loc[valid_json].mean())

    hallucination_rate = _rate_on_json_ok(json_ok["n_hallucinated_any"] > 0)
    hallucination_cid10_rate = _rate_on_json_ok(json_ok["n_cid10_like"] > 0)
    hallucination_invalid_format_rate = _rate_on_json_ok(json_ok["n_invalid_format"] > 0)
    hallucination_not_in_ontology_rate = _rate_on_json_ok(json_ok["n_not_in_ontology"] > 0)

    ciap_valid_rate = float(
        (df["n_codes_valid_ciap"] == df["n_codes_raw"]).mean()
        if n
        else 0.0
    )
    field_completeness_rate = float(df["has_required_field"].mean())

    lat = df.loc[df["is_timeout_or_error"] == 0, "latency_ms"]

    # Jaccard rigoroso por caso
    n_cases_total = int(df["case_id"].nunique())
    jaccards: list[float] = []
    exact_consensus = 0
    cases_used = 0
    cases_excluded = 0

    for _case_id, grp in df.groupby("case_id"):
        sets = [set(_parse_code_list(x)) for x in grp["ciap_codes"].tolist()]
        if not any(len(s) > 0 for s in sets):
            cases_excluded += 1
            continue
        cases_used += 1
        pair_jacs: list[float] = []
        for a, b in itertools.combinations(sets, 2):
            j = _jaccard_nonempty(a, b)
            if j is not None:
                pair_jacs.append(j)
        if pair_jacs:
            jaccards.append(float(sum(pair_jacs) / len(pair_jacs)))
        if all(s == sets[0] for s in sets):
            exact_consensus += 1

    consistency_jaccard_mean = float(np.mean(jaccards)) if jaccards else None
    exact_consensus_rate_mean = (
        float(exact_consensus / cases_used) if cases_used else None
    )
    jaccard_coverage_rate = float(cases_used / n_cases_total) if n_cases_total else 0.0

    return {
        "n_records": n,
        "n_cases": n_cases_total,
        "valid_json_rate": valid_json_rate,
        "parse_failure_rate": parse_failure_rate,
        "field_completeness_rate": field_completeness_rate,
        "empty_response_rate": empty_response_rate,
        "semantic_coverage_rate": semantic_coverage_rate,
        "ciap_valid_rate": ciap_valid_rate,
        "hallucination_rate": hallucination_rate,
        "hallucination_rate_denominator_n": n_json_ok,
        "hallucination_cid10_rate": hallucination_cid10_rate,
        "hallucination_invalid_format_rate": hallucination_invalid_format_rate,
        "hallucination_not_in_ontology_rate": hallucination_not_in_ontology_rate,
        "failure_timeout_rate": float(n_timeout / n) if n else 0.0,
        "latency_ms_mean": float(lat.mean()) if len(lat) else None,
        "latency_ms_std": float(lat.std(ddof=0)) if len(lat) else None,
        "latency_ms_p50": float(lat.quantile(0.5)) if len(lat) else None,
        "latency_ms_p95": float(lat.quantile(0.95)) if len(lat) else None,
        "ram_mb_peak_mean": float(df["ram_mb_peak"].dropna().mean())
        if df["ram_mb_peak"].notna().any()
        else None,
        "vram_mb_peak_mean": float(df["vram_mb_peak"].dropna().mean())
        if df["vram_mb_peak"].notna().any()
        else None,
        "vram_mb_peak_max": float(df["vram_mb_peak"].dropna().max())
        if df["vram_mb_peak"].notna().any()
        else None,
        "consistency_jaccard_mean": consistency_jaccard_mean,
        "jaccard_cases_used": cases_used,
        "jaccard_cases_excluded": cases_excluded,
        "jaccard_coverage_rate": jaccard_coverage_rate,
        "exact_consensus_rate_mean": exact_consensus_rate_mean,
    }


def _write_latex(df: pd.DataFrame, path: Path) -> None:
    lines = [
        "% Metricas rigorosas — benchmark SLM v2-stable (recalculo pos-hoc)",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Benchmark CIAP-2 com metricas semanticas rigorosas (JSON valido no denominador de alucinacao; Jaccard sem $\\emptyset$ vs $\\emptyset$).}",
        "\\label{tab:slm-benchmark-v2-stable-rigorous}",
        "\\footnotesize",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Modelo & JSON & Semant. & Aluc. & Jaccard & Cob. Jacc. & p50 (ms) \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        jac = row.get("consistency_jaccard_mean")
        jac_s = f"{jac:.3f}" if pd.notna(jac) else "---"
        lines.append(
            f"{row['display_name']} & "
            f"{row['valid_json_rate']:.3f} & "
            f"{row['semantic_coverage_rate']:.3f} & "
            f"{row['hallucination_rate']:.3f} & "
            f"{jac_s} & "
            f"{row['jaccard_coverage_rate']:.3f} & "
            f"{row['latency_ms_p50']:.0f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_summary_md(
    *,
    rigorous: pd.DataFrame,
    legacy: pd.DataFrame,
    diff: pd.DataFrame,
    path: Path,
) -> None:
    lines = [
        "# Recalculo rigoroso — metricas benchmark SLM v2-stable",
        "",
        "## Mudancas de definicao",
        "",
        "1. **Alucinacao**: denominador = inferencias com JSON parseavel (`valid_json=1`). "
        "JSON invalido nao conta como 'sem alucinacao'.",
        "2. **Jaccard**: apenas casos com >=1 inferencia com `ciap_codes` nao vazio (pos strict_ciap). "
        "Pares `[]` vs `[]` excluidos (nao sao similaridade 1.0).",
        "3. **Novas metricas**: `semantic_coverage_rate`, `empty_response_rate`, `parse_failure_rate`.",
        "",
        "## Impacto medio (rigoroso - legado)",
        "",
    ]
    delta_cols = [c for c in diff.columns if c.endswith("_delta")]
    for col in sorted(delta_cols):
        metric = col.replace("_delta", "")
        m = diff[col].mean()
        lines.append(f"- `{metric}`: delta medio {m:+.3f}")

    lines.extend(
        [
            "",
            "## Tabela comparativa (rigorosa)",
            "",
            "```\n"
            + rigorous[
                [
                    "display_name",
                    "valid_json_rate",
                    "semantic_coverage_rate",
                    "hallucination_rate",
                    "consistency_jaccard_mean",
                    "jaccard_coverage_rate",
                    "jaccard_cases_excluded",
                ]
            ].to_string(index=False)
            + "\n```",
            "",
            "## Arquivos",
            "",
            "- `aggregate_summary_rigorous.csv`",
            "- `metrics_diff_rigorous_vs_legacy.csv`",
            "- `tabela_resumo_benchmark_rigorous.tex`",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    args = parser.parse_args()
    run_dir = args.run_dir
    by_model = run_dir / "by_model"

    legacy_path = run_dir / "aggregate_summary.csv"
    legacy = pd.read_csv(legacy_path) if legacy_path.is_file() else pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for model_dir in sorted(by_model.iterdir()):
        detail = model_dir / "runs_detailed.csv"
        summary_legacy = model_dir / "summary_model.csv"
        if not detail.is_file():
            continue
        runs_df = pd.read_csv(detail)
        metrics = recalc_from_runs(runs_df)
        if summary_legacy.is_file():
            meta = pd.read_csv(summary_legacy).iloc[0].to_dict()
            for k in (
                "model_id",
                "display_name",
                "gguf_file",
                "quantization",
                "context_size",
                "url",
                "device_hint",
                "expected_records",
                "strict_ciap_filter",
                "temperature",
                "top_p",
                "top_k",
                "n_predict",
                "backend",
            ):
                if k in meta:
                    metrics[k] = meta[k]
        metrics["model_id"] = metrics.get("model_id", model_dir.name)
        rows.append(metrics)

    rigorous = pd.DataFrame(rows)
    rigorous_path = run_dir / "aggregate_summary_rigorous.csv"
    rigorous.to_csv(rigorous_path, index=False, encoding="utf-8")

    # Diff vs legado
    key_cols = ["model_id"]
    compare_metrics = [
        "valid_json_rate",
        "hallucination_rate",
        "hallucination_cid10_rate",
        "hallucination_invalid_format_rate",
        "hallucination_not_in_ontology_rate",
        "consistency_jaccard_mean",
        "exact_consensus_rate_mean",
        "semantic_coverage_rate",
        "empty_response_rate",
        "parse_failure_rate",
    ]
    if not legacy.empty:
        leg = legacy[key_cols + [c for c in compare_metrics if c in legacy.columns]].copy()
        rig = rigorous[key_cols + [c for c in compare_metrics if c in rigorous.columns]].copy()
        merged = leg.merge(rig, on="model_id", suffixes=("_legacy", "_rigorous"))
        for c in compare_metrics:
            if f"{c}_legacy" in merged.columns and f"{c}_rigorous" in merged.columns:
                merged[f"{c}_delta"] = (
                    merged[f"{c}_rigorous"] - merged[f"{c}_legacy"]
                )
        diff_path = run_dir / "metrics_diff_rigorous_vs_legacy.csv"
        merged.to_csv(diff_path, index=False, encoding="utf-8")
    else:
        merged = pd.DataFrame()
        diff_path = run_dir / "metrics_diff_rigorous_vs_legacy.csv"

    sort_df = rigorous.sort_values(
        ["semantic_coverage_rate", "consistency_jaccard_mean", "hallucination_rate"],
        ascending=[False, False, True],
    )
    _write_latex(sort_df, run_dir / "tabela_resumo_benchmark_rigorous.tex")
    _write_summary_md(
        rigorous=sort_df,
        legacy=legacy,
        diff=merged,
        path=run_dir / "RESUMO_RECALCULO_METRICAS_RIGOROSAS.md",
    )

    print(f"[ok] {rigorous_path}")
    print(f"[ok] {diff_path}")
    print(
        sort_df[
            [
                "display_name",
                "hallucination_rate",
                "consistency_jaccard_mean",
                "semantic_coverage_rate",
                "jaccard_cases_excluded",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
