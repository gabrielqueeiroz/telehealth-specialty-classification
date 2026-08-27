# Especialidade — random holdout (14 classes): LoRA vs base

> **Public portfolio note:** SLM accuracy / F1 / latency values below were **not** edited. The "Fallback" column mixes JSON-empty-specialty rates for SLMs with a discarded RF confidence-threshold rate. Do not read that column as current methodology. The retained TF-IDF + RF baseline is `tfidf_rf_final` (Accuracy 0.742, macro-F1 0.624), not the 72.2% / 61.7% RF row.

Protocolo: `specialty_chat_json_v3`, holdout estratificado (1315 teste).
Qwen 2.5-7B base: inferencia **GGUF Q4_K_M** via llama.cpp. Demais bases: HF 4-bit.

| Modelo | LoRA | n | Accuracy | Macro-F1 | Weighted-F1 | Fallback | p50 ms | p95 ms |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen 2.5-3B | sim | 1315 | 74.1% | 0.626 | 0.767 | 0.5% | 2779 | 3762 |
| Qwen 2.5-3B | não | 1315 | 57.6% | 0.469 | 0.622 | 6.0% | 1664 | 2145 |
| Phi 3.5-mini | sim | 1315 | 64.1% | 0.504 | 0.670 | 8.9% | 1688 | 2435 |
| Phi 3.5-mini | não | 1315 | 64.0% | 0.509 | 0.668 | 9.0% | 1329 | 1924 |
| Gemma 2-2B | sim | 1315 | 69.7% | 0.612 | 0.743 | 8.5% | 10953 | 11380 |
| Gemma 2-2B | não | 1315 | 71.9% | 0.565 | 0.737 | 1.4% | 1762 | 2228 |
| Qwen 2.5-7B | não | 1315 | 77.6% | 0.640 | 0.792 | 0.4% | 339 | 539 |
| TF-IDF + RF | n/a | 1315 | 72.2% | 0.607 | 0.736 | 61.7% | 53 | 57 |
