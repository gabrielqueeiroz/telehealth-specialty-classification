# Comparar smoke vs full (LoRA)

Artefatos ficam em `teleconsultations/processed/experiments/v2_latest_slm_lora/` com prefixo fixo:

| Modo  | ID de execucao (config)   | Pastas / ficheiros principais |
|-------|---------------------------|--------------------------------|
| smoke | `v2_lite_qwen25_3b_lora`  | `v2_lite_qwen25_3b_lora_smoke_*` (sem subpasta de checkpoint intermedio no smoke) |
| full  | `v2_lite_qwen25_3b_lora`  | `v2_lite_qwen25_3b_lora_full_*` + `v2_lite_qwen25_3b_lora_full/hf_checkpoints/checkpoint-*` |

Ficheiros uteis (Qwen; ajustar o prefixo se mudar o `experiment_id`):

- Metricas: `v2_lite_qwen25_3b_lora_smoke_metrics.json` vs `v2_lite_qwen25_3b_lora_full_metrics.json`
- Predicoes: `*_smoke_predictions.csv` vs `*_full_predictions.csv`
- Registo: `*_smoke_run_record.json` vs `*_full_run_record.json`
- Config congelada: `v2_lite_qwen25_3b_lora_training_config.json` (atualiza a cada run; fazer copia com data se quiser historico)
- **Adapter final (apos o treino terminar):** `v2_lite_qwen25_3b_lora_full/adapter/`
- **Checkpoints intermedios (só full, se `checkpoint_save` ativo):** `v2_lite_qwen25_3b_lora_full/hf_checkpoints/checkpoint-*/`

O diretorio `adapter/` no fim do full e o ultimo passo de treino; se o run cair, podes retomar a partir de `hf_checkpoints` (ve nota em `docs/RUNBOOK_EXECUCAO_V2_LORA.md` ou HuggingFace `Trainer` `resume_from_checkpoint`).

## Ler metricas lado a lado (PowerShell)

```powershell
Get-Content "teleconsultations/processed/experiments/v2_latest_slm_lora/v2_lite_qwen25_3b_lora_smoke_metrics.json"
Get-Content "teleconsultations/processed/experiments/v2_latest_slm_lora/v2_lite_qwen25_3b_lora_full_metrics.json"
```

## Resultado observado (Qwen LoRA, 2026-04-27/28)

Comparacao direta entre:
- `v2_lite_qwen25_3b_lora_smoke_metrics.json` (`n_eval=40`)
- `v2_lite_qwen25_3b_lora_full_metrics.json` (`n_eval=316`)

| Metrica | Smoke | Full | Delta absoluto | Delta relativo |
|---|---:|---:|---:|---:|
| accuracy | 0.5000 | 0.8449 | +0.3449 | +68.99% |
| macro_f1 | 0.4116 | 0.7146 | +0.3030 | +73.63% |
| weighted_f1 | 0.5426 | 0.8258 | +0.2832 | +52.19% |
| critical_recall_macro | 0.1429 | 0.9375 | +0.7946 | +556.25% |
| fallback_rate | 0.3750 | 0.0000 | -0.3750 | -100.00% |
| latency_p50_ms | 2058.04 | 2841.42 | +783.38 ms | +38.06% |
| latency_p95_ms | 3415.66 | 8885.44 | +5469.78 ms | +160.14% |

Leitura rapida:
- Qualidade de classificacao melhora de forma forte no full em todas as metricas principais.
- `critical_recall_macro` salta para 0.9375 e `fallback_rate` cai para 0.0 no full.
- Latencia piora no full (p50/p95); tratar como trade-off esperado da avaliacao completa.

## Resultado Phi e decisao final

Comparacao direta (mesmo protocolo temporal):

| Metrica | Qwen full | Phi full | Phi full (reeval strict) | Phi smoke fixqkv |
|---|---:|---:|---:|---:|
| accuracy | 0.8449 | 0.1424 | 0.0000 | 0.0000 |
| macro_f1 | 0.7146 | 0.0439 | 0.0000 | 0.0000 |
| weighted_f1 | 0.8258 | 0.1145 | 0.0000 | 0.0000 |
| critical_recall_macro | 0.9375 | 0.4375 | 0.0000 | 0.0000 |
| fallback_rate | 0.0000 | 0.0665 | 1.0000 | 1.0000 |
| latency_p50_ms | 2841.42 | 3255.03 | 11125.02 | 12120.50 |
| latency_p95_ms | 8885.44 | 9625.69 | 20589.37 | 22321.55 |

Leitura rapida:
- O `Phi` ficou muito abaixo do `Qwen` em qualidade e latencia.
- A reavaliacao estrita (`full_reeval_strict`) eliminou acertos artificiais por parsing permissivo e mostrou degradacao total (`fallback_rate=1.0`).
- Ajuste final de arquitetura (`fixqkv` no smoke) nao recuperou desempenho.

Decisao da rodada:
- **Seguir com `Qwen/Qwen2.5-3B-Instruct` como candidato principal.**
- `Phi-3.5-mini` fica fora do caminho critico desta iteracao por restricao de tempo.

## Nao sobrescrever o smoke

Smoke e full usam sufixos distintos (`_smoke_` / `_full_`); a pasta de run e `v2_lite_qwen25_3b_lora_full/` vs `v2_lite_qwen25_3b_lora_smoke/`. Nao apagar o `*_smoke_*` antes de arquivar comparacao.
