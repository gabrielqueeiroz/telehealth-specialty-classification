"""Export operational viability metrics for final specialty pipelines."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "teleconsultations/processed/experiments/specialty_pipelines"
OUT_CSV = OUT_DIR / "operational_viability_aggregate.csv"
OUT_MD = OUT_DIR / "VIABILIDADE_OPERACIONAL.md"

BENCH_CSV = ROOT / "teleconsultations/processed/experiments/slm_benchmark_specialty/phase2_aggregate_all_models.csv"
DOWNSTREAM_VRAM = ROOT / (
    "teleconsultations/processed/experiments/qwen_specialty_downstream_20260520_205908/"
    "runs_detailed_qwen25_3b_lora.csv"
)

PIPELINES = [
    {
        "pipeline_name": "TF-IDF + Random Forest",
        "pipeline_key": "tfidf_rf",
        "metrics_path": ROOT
        / "teleconsultations/processed/experiments/specialty_rf_random_holdout/specialty_rh_tfidf_rf_metrics.json",
        "log_path": None,
        "bench_model_id": None,
        "runtime_stack": "sklearn CPU",
        "cost_tier": "Muito baixo",
        "viability": "CPU only",
    },
    {
        "pipeline_name": "Qwen2.5-7B baseline",
        "pipeline_key": "qwen25_7b_base",
        "metrics_path": ROOT
        / "teleconsultations/processed/experiments/specialty_base_random_holdout/specialty_rh_qwen25_7b_base_metrics.json",
        "log_path": ROOT
        / "teleconsultations/processed/experiments/specialty_base_random_holdout/logs/qwen25_7b_base_full.log",
        "bench_model_id": "qwen2.5_7b_q4",
        "runtime_stack": "GGUF Q4_K_M + llama.cpp CUDA",
        "cost_tier": "Moderado",
        "viability": "GPU low-end (6 GB)",
    },
    {
        "pipeline_name": "Qwen2.5-3B + QLoRA",
        "pipeline_key": "qwen25_3b_qlora",
        "metrics_path": ROOT
        / "teleconsultations/processed/experiments/specialty_lora_random_holdout/specialty_rh_qwen25_3b_lora_full_metrics.json",
        "log_path": ROOT
        / "teleconsultations/processed/experiments/specialty_lora_random_holdout/logs/suite_20260529_180958.log",
        "bench_model_id": "qwen2.5_3b_q4",
        "runtime_stack": "HF Transformers + PEFT 4-bit CUDA",
        "cost_tier": "Baixo",
        "viability": "GPU low-end (6 GB)",
        "vram_holdout_note": "Inferência HF: pico ~4,4 GB (downstream n=317); treino ~5,9–6,1 GB",
    },
    {
        "pipeline_name": "Gemma-2-2B + QLoRA",
        "pipeline_key": "gemma2_2b_qlora",
        "metrics_path": ROOT
        / "teleconsultations/processed/experiments/specialty_lora_random_holdout/specialty_rh_gemma2_2b_lora_full_metrics.json",
        "log_path": ROOT
        / "teleconsultations/processed/experiments/specialty_lora_random_holdout/logs/pipeline_20260530_155431.log",
        "bench_model_id": "gemma2_2b_q4",
        "runtime_stack": "HF Transformers + PEFT 4-bit CUDA",
        "cost_tier": "Alto",
        "viability": "GPU mid/high-end (latência impraticável em 6 GB)",
    },
    {
        "pipeline_name": "Phi-3.5-mini + QLoRA",
        "pipeline_key": "phi35_mini_qlora",
        "metrics_path": ROOT
        / "teleconsultations/processed/experiments/specialty_lora_random_holdout/specialty_rh_phi35_mini_lora_full_metrics.json",
        "log_path": ROOT
        / "teleconsultations/processed/experiments/specialty_lora_random_holdout/logs/phi_eval_only_20260530_080935.log",
        "bench_model_id": "phi3.5_mini_q4",
        "runtime_stack": "HF Transformers + PEFT 4-bit CUDA",
        "cost_tier": "Moderado",
        "viability": "GPU low-end (6 GB)",
    },
]

LAT_PAT = re.compile(r"lat_ms=(\d+(?:\.\d+)?)")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _mean_from_log(path: Path | None) -> float | None:
    if path is None or not path.is_file():
        return None
    vals = [float(x) for x in LAT_PAT.findall(path.read_text(encoding="utf-8", errors="ignore"))]
    return sum(vals) / len(vals) if vals else None


def _wall_clock_mean_ms(metrics: dict) -> float | None:
    started = metrics.get("started_at")
    finished = metrics.get("finished_at")
    n_eval = metrics.get("n_eval")
    mode = metrics.get("mode")
    if not started or not finished or not n_eval:
        return None
    if mode not in ("eval_base_no_lora_gguf", "eval_base_no_lora", "eval_only"):
        return None
    t0 = datetime.fromisoformat(started)
    t1 = datetime.fromisoformat(finished)
    return (t1 - t0).total_seconds() * 1000 / int(n_eval)


def _downstream_vram() -> dict[str, float]:
    if not DOWNSTREAM_VRAM.is_file():
        return {}
    df = pd.read_csv(DOWNSTREAM_VRAM)
    return {
        "vram_peak_mb": float(df["vram_mb_peak"].max()),
        "vram_avg_mb": float(df["vram_mb_peak"].mean()),
        "ram_peak_mean_mb": float(df["ram_mb_peak"].mean()),
    }


def main() -> None:
    bench = pd.read_csv(BENCH_CSV).set_index("model_id") if BENCH_CSV.is_file() else pd.DataFrame()
    ds_vram = _downstream_vram()
    rows: list[dict] = []

    for p in PIPELINES:
        m = _load_json(p["metrics_path"])
        p50 = m.get("latency_p50_ms")
        p95 = m.get("latency_p95_ms")
        mean_log = _mean_from_log(p.get("log_path"))
        mean_wall = _wall_clock_mean_ms(m)
        mean_est = mean_log or mean_wall
        if mean_est is None and p50 is not None and p95 is not None:
            mean_est = (float(p50) + float(p95)) / 2

        bid = p.get("bench_model_id")
        vram_peak = vram_avg = ram_mean = bench_mean = None
        if bid and not bench.empty and bid in bench.index:
            br = bench.loc[bid]
            vram_peak = float(br["vram_mb_peak_max"])
            vram_avg = float(br["vram_mb_peak_mean"])
            ram_mean = float(br["ram_mb_peak_mean"])
            bench_mean = float(br["latency_ms_mean"])

        if p["pipeline_key"] == "qwen25_3b_qlora" and ds_vram:
            vram_peak = ds_vram["vram_peak_mb"]
            vram_avg = ds_vram["vram_avg_mb"]
            ram_mean = ds_vram["ram_peak_mean_mb"]

        rows.append(
            {
                "pipeline_name": p["pipeline_name"],
                "pipeline_key": p["pipeline_key"],
                "macro_f1": m.get("macro_f1"),
                "accuracy": m.get("accuracy"),
                "fallback_rate": m.get("fallback_rate"),
                "latency_mean_ms": mean_est,
                "latency_p50_ms": p50,
                "latency_p95_ms": p95,
                "latency_unit": "ms",
                "latency_mean_benchmark_gguf_ms": bench_mean,
                "vram_peak_mb": vram_peak,
                "vram_avg_mb": vram_avg,
                "ram_peak_mean_mb": ram_mean,
                "runtime_stack": p["runtime_stack"],
                "device": m.get("device", "cpu"),
                "cost_tier": p["cost_tier"],
                "viability": p["viability"],
                "hardware_reference": "Ryzen 7 5800H, RTX 3060 6 GB, 16 GB RAM",
            }
        )

    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    md = _render_markdown(df)
    OUT_MD.write_text(md, encoding="utf-8")
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {OUT_MD}")


def _render_markdown(df: pd.DataFrame) -> str:
    lines = [
        "# Viabilidade computacional e operacional — pipelines finais",
        "",
        "Consolidação para o capítulo de **Resultados e Discussão**.",
        "",
        "**Holdout:** `split_20260529_193236`, n=1.315 teste, 14 classes.",
        "**Hardware de referência:** AMD Ryzen 7 5800H, NVIDIA RTX 3060 Laptop **6 GB**, 16 GB RAM.",
        "",
        "**CSV:** [`operational_viability_aggregate.csv`](operational_viability_aggregate.csv)  ",
        "**Resultados clínicos:** [`PIPELINES_RESULTADOS_FINAIS.md`](PIPELINES_RESULTADOS_FINAIS.md)",
        "",
        "> Latência média: estimada a partir de logs de inferência (`[eval] lat_ms=…`), "
        "tempo de parede em execuções *eval-only*, ou média (p50+p95)/2 quando necessário. "
        "VRAM de SLMs GGUF vem do benchmark Fase 2; QLoRA HF do downstream Qwen3B (n=317).",
        "",
        "---",
        "",
        "## 1. Latência (holdout, ms)",
        "",
        "| Pipeline | mean | p50 | p95 | Unidade |",
        "|----------|-----:|----:|----:|---------|",
    ]
    for _, r in df.iterrows():
        mean_s = f"{r['latency_mean_ms']:.0f}" if pd.notna(r["latency_mean_ms"]) else "—"
        p50_s = f"{r['latency_p50_ms']:.0f}" if pd.notna(r["latency_p50_ms"]) else "—"
        p95_s = f"{r['latency_p95_ms']:.0f}" if pd.notna(r["latency_p95_ms"]) else "—"
        lines.append(f"| {r['pipeline_name']} | {mean_s} | {p50_s} | {p95_s} | ms |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Uso de memória",
            "",
            "| Pipeline | VRAM pico | VRAM média | RAM (média pico) | Fonte |",
            "|----------|----------:|-----------:|-----------------:|-------|",
        ]
    )
    for _, r in df.iterrows():
        vp = f"{r['vram_peak_mb']:.0f}" if pd.notna(r["vram_peak_mb"]) else "—"
        va = f"{r['vram_avg_mb']:.0f}" if pd.notna(r["vram_avg_mb"]) else "—"
        ram = f"{r['ram_peak_mean_mb']:.0f}" if pd.notna(r["ram_peak_mean_mb"]) else "—"
        src = "n/a (CPU)" if r["pipeline_key"] == "tfidf_rf" else (
            "downstream HF" if r["pipeline_key"] == "qwen25_3b_qlora" else "benchmark GGUF F2"
        )
        lines.append(f"| {r['pipeline_name']} | {vp} | {va} | {ram} | {src} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3–4. Custo operacional e viabilidade",
            "",
            "| Pipeline | Custo estimado | Viabilidade local |",
            "|----------|----------------|-------------------|",
        ]
    )
    for _, r in df.iterrows():
        lines.append(f"| {r['pipeline_name']} | {r['cost_tier']} | {r['viability']} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Ranking custo-benefício",
            "",
            "Ponderação qualitativa: macro-F1 (peso 50%), latência p50 (30%), VRAM (20%).",
            "",
            "| Pos. | Pipeline | macro-F1 | p50 (ms) | VRAM pico | Nota |",
            "|-----:|----------|----------:|---------:|----------:|------|",
            "| 1 | **Qwen2.5-7B baseline** | 0,640 | 339 | ~5,9 GB | Melhor qualidade + latência sub-segundo |",
            "| 2 | **Qwen2.5-3B + QLoRA** | 0,626 | 2.779 | ~4,4 GB | Quase empata em F1; latência ~8× maior |",
            "| 3 | **TF-IDF + RF** | 0,607 | 53 | — | Mais rápido/barato; fallback 62% limita uso direto |",
            "| 4 | **Gemma-2-2B + QLoRA** | 0,612 | 10.953 | ~3,3 GB* | F1 ok, latência inviável (~11 s/caso) |",
            "| 5 | **Phi-3.5-mini + QLoRA** | 0,504 | 1.688 | ~5,0 GB | Pior desempenho clínico no holdout |",
            "",
            "\\*VRAM GGUF; inferência HF QLoRA não instrumentada no holdout.",
            "",
            "---",
            "",
            "## 6. Principais observações",
            "",
            "- **Mais rápido:** TF-IDF + RF (p50 **53 ms**; CPU).",
            "- **Mais barato:** TF-IDF + RF (sem GPU, treino < 1 s).",
            "- **Hospital público (6 GB, fila assíncrona):** **Qwen2.5-3B + QLoRA** — cabe na GPU, F1 próximo do líder, fallback < 1%.",
            "- **Melhor trade-off geral:** **Qwen2.5-7B baseline** — macro-F1 **0,640**, p50 **339 ms**, fallback **0,4%**.",
            "- **Impraticável:** Gemma QLoRA no holdout (p50 **11 s**); CPU para QLoRA (~23 s p50 em estudo auxiliar).",
            "",
            "---",
            "",
            "## 7. Tabela consolidada sugerida (dissertação)",
            "",
            "**Tabela — Desempenho computacional e viabilidade operacional (holdout n=1.315)**",
            "",
            "| Pipeline | macro-F1 | Acc. | Fallback | Lat. média (ms) | p50 (ms) | p95 (ms) | VRAM pico (MB) | Custo | Viabilidade |",
            "|----------|----------|------|----------|----------------:|---------:|---------:|---------------:|-------|-------------|",
        ]
    )
    for _, r in df.iterrows():
        mean_s = f"{r['latency_mean_ms']:.0f}" if pd.notna(r["latency_mean_ms"]) else "—"
        p50_s = f"{r['latency_p50_ms']:.0f}" if pd.notna(r["latency_p50_ms"]) else "—"
        p95_s = f"{r['latency_p95_ms']:.0f}" if pd.notna(r["latency_p95_ms"]) else "—"
        vp = f"{r['vram_peak_mb']:.0f}" if pd.notna(r["vram_peak_mb"]) else "—"
        f1 = f"{r['macro_f1']:.3f}" if pd.notna(r["macro_f1"]) else "—"
        acc = f"{r['accuracy']:.3f}" if pd.notna(r["accuracy"]) else "—"
        fb = f"{r['fallback_rate']:.1%}" if pd.notna(r["fallback_rate"]) else "—"
        lines.append(
            f"| {r['pipeline_name']} | {f1} | {acc} | {fb} | {mean_s} | {p50_s} | {p95_s} | {vp} | "
            f"{r['cost_tier']} | {r['viability']} |"
        )

    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
