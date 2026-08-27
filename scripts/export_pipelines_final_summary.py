"""Export consolidated final pipeline results (specialty random holdout)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "teleconsultations/processed/experiments/specialty_pipelines"
OUT_CSV = OUT_DIR / "pipelines_final_aggregate.csv"

PIPELINES = [
    {
        "pipeline_name": "TF-IDF + Random Forest",
        "pipeline_key": "tfidf_rf_final",
        "metrics_path": ROOT
        / "teleconsultations/processed/experiments/specialty_rf_random_holdout/tfidf_rf_final/metrics.json",
        "lora_enabled": False,
        "benchmark_model_id": None,
    },
    {
        "pipeline_name": "Gemma-2-2B + QLoRA",
        "pipeline_key": "gemma2_2b_qlora",
        "metrics_path": ROOT
        / "teleconsultations/processed/experiments/specialty_lora_random_holdout/specialty_rh_gemma2_2b_lora_full_metrics.json",
        "base_metrics_path": ROOT
        / "teleconsultations/processed/experiments/specialty_base_random_holdout/specialty_rh_gemma2_2b_base_metrics.json",
        "lora_enabled": True,
        "benchmark_model_id": "gemma2_2b_q4",
    },
    {
        "pipeline_name": "Phi-3.5-mini + QLoRA",
        "pipeline_key": "phi35_mini_qlora",
        "metrics_path": ROOT
        / "teleconsultations/processed/experiments/specialty_lora_random_holdout/specialty_rh_phi35_mini_lora_full_metrics.json",
        "base_metrics_path": ROOT
        / "teleconsultations/processed/experiments/specialty_base_random_holdout/specialty_rh_phi35_mini_base_metrics.json",
        "lora_enabled": True,
        "benchmark_model_id": "phi3.5_mini_q4",
    },
    {
        "pipeline_name": "Qwen2.5-3B + QLoRA",
        "pipeline_key": "qwen25_3b_qlora",
        "metrics_path": ROOT
        / "teleconsultations/processed/experiments/specialty_lora_random_holdout/specialty_rh_qwen25_3b_lora_full_metrics.json",
        "base_metrics_path": ROOT
        / "teleconsultations/processed/experiments/specialty_base_random_holdout/specialty_rh_qwen25_3b_base_metrics.json",
        "lora_enabled": True,
        "benchmark_model_id": "qwen2.5_3b_q4",
    },
    {
        "pipeline_name": "Qwen2.5-7B-Instruct (baseline, sem QLoRA)",
        "pipeline_key": "qwen25_7b_base",
        "metrics_path": ROOT
        / "teleconsultations/processed/experiments/specialty_base_random_holdout/specialty_rh_qwen25_7b_base_metrics.json",
        "lora_enabled": False,
        "benchmark_model_id": "qwen2.5_7b_q4",
    },
]

BENCH_CSV = ROOT / "teleconsultations/processed/experiments/slm_benchmark_specialty/phase2_aggregate_all_models.csv"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    bench = pd.read_csv(BENCH_CSV).set_index("model_id") if BENCH_CSV.is_file() else pd.DataFrame()
    rows: list[dict] = []
    for p in PIPELINES:
        m = _load_json(p["metrics_path"])
        row = {
            "pipeline_name": p["pipeline_name"],
            "pipeline_key": p["pipeline_key"],
            "experiment_id": m.get("experiment_id"),
            "metrics_file": str(p["metrics_path"].relative_to(ROOT)),
            "n_eval": m.get("n_eval"),
            "n_classes_eval": m.get("n_classes_eval", 14),
            "cohort_split_id": m.get("cohort_split_id", "split_20260529_193236"),
            "accuracy": m.get("accuracy"),
            "macro_f1": m.get("macro_f1"),
            "weighted_f1": m.get("weighted_f1"),
            "precision_macro": m.get("precision_macro", m.get("macro_precision")),
            "recall_macro": m.get("recall_macro", m.get("macro_recall")),
            "fallback_rate": m.get("fallback_rate"),
            "critical_recall_macro": m.get("critical_recall_macro"),
            "latency_p50_ms": m.get("latency_p50_ms"),
            "latency_p95_ms": m.get("latency_p95_ms"),
            "lora_enabled": p["lora_enabled"],
        }
        base_path = p.get("base_metrics_path")
        if base_path and base_path.is_file():
            b = _load_json(base_path)
            row["holdout_base_macro_f1"] = b.get("macro_f1")
            row["holdout_base_accuracy"] = b.get("accuracy")
            row["holdout_delta_macro_f1"] = (m.get("macro_f1") or 0) - (b.get("macro_f1") or 0)
            row["holdout_delta_accuracy"] = (m.get("accuracy") or 0) - (b.get("accuracy") or 0)
            row["base_metrics_file"] = str(base_path.relative_to(ROOT))
        bid = p.get("benchmark_model_id")
        if bid and not bench.empty and bid in bench.index:
            br = bench.loc[bid]
            row["benchmark_phase2_macro_f1"] = br["macro_f1"]
            row["benchmark_phase2_accuracy"] = br["accuracy"]
            row["benchmark_delta_macro_f1"] = (m.get("macro_f1") or 0) - br["macro_f1"]
            row["benchmark_delta_accuracy"] = (m.get("accuracy") or 0) - br["accuracy"]
        rows.append(row)

    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(df)} pipelines to {OUT_CSV}")


if __name__ == "__main__":
    main()
