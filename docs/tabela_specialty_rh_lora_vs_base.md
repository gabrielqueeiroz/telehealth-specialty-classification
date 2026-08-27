# Especialidade — random holdout (14 classes): LoRA vs base

Protocolo: `specialty_chat_json_v3`, holdout estratificado (1315 teste).
Qwen 2.5-7B base: inferencia **GGUF Q4_K_M** via llama.cpp. Demais bases: HF 4-bit.
TF-IDF + RF: baseline clássico retido — `primary_text` only, sem bloco CIAP, decisão argmax (`tfidf_rf_final`).
Latência p50/p95 dos SLMs vem dos JSON originais de holdout. O artefato `tfidf_rf_final` não registra latência de inferência.

| Modelo | LoRA | n | Accuracy | Macro-F1 | Weighted-F1 | p50 ms | p95 ms |
|---|:---:|---:|---:|---:|---:|---:|---:|
| Qwen 2.5-3B | sim | 1315 | 74.1% | 0.626 | 0.767 | 2779 | 3762 |
| Qwen 2.5-3B | não | 1315 | 57.6% | 0.469 | 0.622 | 1664 | 2145 |
| Phi 3.5-mini | sim | 1315 | 64.1% | 0.504 | 0.670 | 1688 | 2435 |
| Phi 3.5-mini | não | 1315 | 64.0% | 0.509 | 0.668 | 1329 | 1924 |
| Gemma 2-2B | sim | 1315 | 69.7% | 0.612 | 0.743 | 10953 | 11380 |
| Gemma 2-2B | não | 1315 | 71.9% | 0.565 | 0.737 | 1762 | 2228 |
| Qwen 2.5-7B | não | 1315 | 77.6% | 0.640 | 0.792 | 339 | 539 |
| TF-IDF + RF | n/a | 1315 | 74.2% | 0.624 | 0.755 | — | — |
