# Qwen2.5-3B + LoRA — CPU vs GPU

Experimento: `v2_lite_qwen25_3b_lora_cpu_vs_gpu_metrics.json` | `n_eval` = 316 (mesmo holdout)

| Dispositivo | Accuracy | Macro-F1 | Weighted-F1 | Fallback | Latência p50 (ms) | Latência p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 0.858 | 0.720 | 0.838 | 0.000 | 22825 | 53838 |
| GPU (CUDA) | 0.845 | 0.715 | 0.826 | 0.000 | 1230 | 2269 |

**Leitura:** métricas de classificação muito próximas; GPU reduz latência em ~18× (p50).
