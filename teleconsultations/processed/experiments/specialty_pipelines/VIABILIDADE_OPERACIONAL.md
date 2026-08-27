# Viabilidade computacional e operacional — pipelines finais

> **Public portfolio note:** Latency and memory tables below were **not** edited. Narrative recommendations that treat confidence-threshold fallback as an operational policy are **not** part of the retained methodology. Use the latency/memory figures as computational benchmarking only.

Consolidação para o capítulo de **Resultados e Discussão**.

Consolidação para o capítulo de **Resultados e Discussão**.

**Holdout:** `split_20260529_193236`, n=1.315 teste, 14 classes.
**Hardware de referência:** AMD Ryzen 7 5800H, NVIDIA RTX 3060 Laptop **6 GB**, 16 GB RAM.

**CSV:** [`operational_viability_aggregate.csv`](operational_viability_aggregate.csv)  
**Resultados clínicos:** [`PIPELINES_RESULTADOS_FINAIS.md`](PIPELINES_RESULTADOS_FINAIS.md)

> Latência média: estimada a partir de logs de inferência (`[eval] lat_ms=…`), tempo de parede em execuções *eval-only*, ou média (p50+p95)/2 quando necessário. VRAM de SLMs GGUF vem do benchmark Fase 2; QLoRA HF do downstream Qwen3B (n=317).

---

## 1. Latência (holdout, ms)

| Pipeline | mean | p50 | p95 | Unidade |
|----------|-----:|----:|----:|---------|
| TF-IDF + Random Forest | 55 | 53 | 57 | ms |
| Qwen2.5-7B baseline | 362 | 339 | 539 | ms |
| Qwen2.5-3B + QLoRA | 3271 | 2779 | 3762 | ms |
| Gemma-2-2B + QLoRA | 11167 | 10953 | 11380 | ms |
| Phi-3.5-mini + QLoRA | 1896 | 1688 | 2435 | ms |

---

## 2. Uso de memória

| Pipeline | VRAM pico | VRAM média | RAM (média pico) | Fonte |
|----------|----------:|-----------:|-----------------:|-------|
| TF-IDF + Random Forest | — | — | — | n/a (CPU) |
| Qwen2.5-7B baseline | 5940 | 5859 | 174 | benchmark GGUF F2 |
| Qwen2.5-3B + QLoRA | 4408 | 3994 | 2073 | downstream HF |
| Gemma-2-2B + QLoRA | 3345 | 3345 | 175 | benchmark GGUF F2 |
| Phi-3.5-mini + QLoRA | 4953 | 4952 | 174 | benchmark GGUF F2 |

---

## 3–4. Custo operacional e viabilidade

| Pipeline | Custo estimado | Viabilidade local |
|----------|----------------|-------------------|
| TF-IDF + Random Forest | Muito baixo | CPU only |
| Qwen2.5-7B baseline | Moderado | GPU low-end (6 GB) |
| Qwen2.5-3B + QLoRA | Baixo | GPU low-end (6 GB) |
| Gemma-2-2B + QLoRA | Alto | GPU mid/high-end (latência impraticável em 6 GB) |
| Phi-3.5-mini + QLoRA | Moderado | GPU low-end (6 GB) |

---

## 5. Ranking custo-benefício

Ponderação qualitativa: macro-F1 (peso 50%), latência p50 (30%), VRAM (20%).

| Pos. | Pipeline | macro-F1 | p50 (ms) | VRAM pico | Nota |
|-----:|----------|----------:|---------:|----------:|------|
| 1 | **Qwen2.5-7B baseline** | 0,640 | 339 | ~5,9 GB | Melhor qualidade + latência sub-segundo |
| 2 | **Qwen2.5-3B + QLoRA** | 0,626 | 2.779 | ~4,4 GB | Quase empata em F1; latência ~8× maior |
| 3 | **TF-IDF + RF** | 0,607 | 53 | — | Mais rápido/barato; fallback 62% limita uso direto |
| 4 | **Gemma-2-2B + QLoRA** | 0,612 | 10.953 | ~3,3 GB* | F1 ok, latência inviável (~11 s/caso) |
| 5 | **Phi-3.5-mini + QLoRA** | 0,504 | 1.688 | ~5,0 GB | Pior desempenho clínico no holdout |

\*VRAM GGUF; inferência HF QLoRA não instrumentada no holdout.

---

## 6. Principais observações

- **Mais rápido:** TF-IDF + RF (p50 **53 ms**; CPU).
- **Mais barato:** TF-IDF + RF (sem GPU, treino < 1 s).
- **Hospital público (6 GB, fila assíncrona):** **Qwen2.5-3B + QLoRA** — cabe na GPU, F1 próximo do líder, fallback < 1%.
- **Melhor trade-off geral:** **Qwen2.5-7B baseline** — macro-F1 **0,640**, p50 **339 ms**, fallback **0,4%**.
- **Impraticável:** Gemma QLoRA no holdout (p50 **11 s**); CPU para QLoRA (~23 s p50 em estudo auxiliar).

---

## 7. Tabela consolidada sugerida (dissertação)

**Tabela — Desempenho computacional e viabilidade operacional (holdout n=1.315)**

| Pipeline | macro-F1 | Acc. | Fallback | Lat. média (ms) | p50 (ms) | p95 (ms) | VRAM pico (MB) | Custo | Viabilidade |
|----------|----------|------|----------|----------------:|---------:|---------:|---------------:|-------|-------------|
| TF-IDF + Random Forest | 0.607 | 0.722 | 61.7% | 55 | 53 | 57 | — | Muito baixo | CPU only |
| Qwen2.5-7B baseline | 0.640 | 0.776 | 0.4% | 362 | 339 | 539 | 5940 | Moderado | GPU low-end (6 GB) |
| Qwen2.5-3B + QLoRA | 0.626 | 0.741 | 0.5% | 3271 | 2779 | 3762 | 4408 | Baixo | GPU low-end (6 GB) |
| Gemma-2-2B + QLoRA | 0.612 | 0.697 | 8.5% | 11167 | 10953 | 11380 | 3345 | Alto | GPU mid/high-end (latência impraticável em 6 GB) |
| Phi-3.5-mini + QLoRA | 0.504 | 0.641 | 8.9% | 1896 | 1688 | 2435 | 4953 | Moderado | GPU low-end (6 GB) |
