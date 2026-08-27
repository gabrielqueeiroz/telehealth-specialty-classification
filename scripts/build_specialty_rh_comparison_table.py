"""
Gera tabela comparativa LoRA vs base (random holdout, JSON v3).

Le metricas em:
  specialty_lora_random_holdout/specialty_rh_*_full_metrics.json
  specialty_base_random_holdout/specialty_rh_*_base_metrics.json
  specialty_rf_random_holdout/tfidf_rf_final/metrics.json
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LORA_DIR = REPO / "teleconsultations/processed/experiments/specialty_lora_random_holdout"
BASE_DIR = REPO / "teleconsultations/processed/experiments/specialty_base_random_holdout"
RF_METRICS = (
    REPO
    / "teleconsultations/processed/experiments/specialty_rf_random_holdout/tfidf_rf_final/metrics.json"
)
OUT_MD = REPO / "docs/tabela_specialty_rh_lora_vs_base.md"

MODELS = (
    ("Qwen 2.5-3B", "specialty_rh_qwen25_3b", True),
    ("Phi 3.5-mini", "specialty_rh_phi35_mini", True),
    ("Gemma 2-2B", "specialty_rh_gemma2_2b", True),
)

# Referencia adicional (sem LoRA neste experimento).
BASE_ONLY_MODELS = (
    ("Qwen 2.5-7B", "specialty_rh_qwen25_7b"),
)


def _load(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _pct(x: float | int | None) -> str:
    if x is None:
        return "—"
    return f"{100.0 * float(x):.1f}%"


def _f1(x: float | int | None) -> str:
    if x is None:
        return "—"
    return f"{float(x):.3f}"


def _ms(x: float | int | None) -> str:
    if x is None:
        return "—"
    return f"{float(x):.0f}"


def _row(model: str, lora: str, m: dict | None) -> str:
    if m is None:
        return f"| {model} | {lora} | — | — | — | — | — | — |"
    return (
        f"| {model} | {lora} "
        f"| {m.get('n_eval', '—')} "
        f"| {_pct(m.get('accuracy'))} "
        f"| {_f1(m.get('macro_f1'))} "
        f"| {_f1(m.get('weighted_f1'))} "
        f"| {_ms(m.get('latency_p50_ms'))} "
        f"| {_ms(m.get('latency_p95_ms'))} |"
    )


def main() -> None:
    lines = [
        "# Especialidade — random holdout (14 classes): LoRA vs base",
        "",
        "Protocolo: `specialty_chat_json_v3`, holdout estratificado (1315 teste).",
        "Qwen 2.5-7B base: inferencia **GGUF Q4_K_M** via llama.cpp. Demais bases: HF 4-bit.",
        "TF-IDF + RF: baseline clássico retido — `primary_text` only, sem bloco CIAP, decisão argmax (`tfidf_rf_final`).",
        "Latência p50/p95 dos SLMs vem dos JSON originais de holdout. O artefato `tfidf_rf_final` não registra latência de inferência.",
        "",
        "| Modelo | LoRA | n | Accuracy | Macro-F1 | Weighted-F1 | p50 ms | p95 ms |",
        "|---|:---:|---:|---:|---:|---:|---:|---:|",
    ]

    missing: list[str] = []
    for display, stem, has_lora in MODELS:
        lora = _load(LORA_DIR / f"{stem}_lora_full_metrics.json") if has_lora else None
        base = _load(BASE_DIR / f"{stem}_base_metrics.json")
        if has_lora and lora is None:
            missing.append(f"{stem}_lora_full_metrics.json")
        if base is None:
            missing.append(f"{stem}_base_metrics.json")
        if has_lora:
            lines.append(_row(display, "sim", lora))
        lines.append(_row(display, "não", base))

    for display, stem in BASE_ONLY_MODELS:
        base = _load(BASE_DIR / f"{stem}_base_metrics.json")
        if base is None:
            missing.append(f"{stem}_base_metrics.json")
        lines.append(_row(display, "não", base))

    rf = _load(RF_METRICS)
    if rf is None:
        missing.append("tfidf_rf_final/metrics.json")
    lines.append(_row("TF-IDF + RF", "n/a", rf))

    if missing:
        lines.extend(["", "## Pendente", ""])
        for name in sorted(set(missing)):
            lines.append(f"- `{name}`")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "output": str(OUT_MD), "missing": sorted(set(missing))}, indent=2))


if __name__ == "__main__":
    main()
