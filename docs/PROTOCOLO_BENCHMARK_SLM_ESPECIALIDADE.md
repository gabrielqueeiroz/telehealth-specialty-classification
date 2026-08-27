# Protocolo — Benchmark SLM (classificação de especialidade)

Branch dedicada: **`experiment/slm-benchmark-especialidade`**.

## Objetivo

Avaliar backbones SLM (GGUF / llama.cpp) na **mesma tarefa do pipeline principal**: sugerir **uma** especialidade a partir de `primary_text`, com vocabulário fechado de **19** classes.

## Coorte e vocabulário

| Item | Valor |
|------|--------|
| Coorte | v2-stable: registro ≥ 2025-01-01, `completed`, `min_label_count=5`, neurologia repartida |
| Especialidades | 19 (ver `fixed_samples/vocabulario_19_especialidades.json`) |
| Normalização | `Reumatologia adulto` → **Reumatologia Adulto** (`teleconsultations/dataset.py`) |

## Amostras estratificadas (fixas)

Geradas com `random_state=42`, **mínimo 1 caso por especialidade** quando n ≥ 19.

Distribuição detalhada: [`PROTOCOLO_BENCHMARK_SLM_ESPECIALIDADE_AMOSTRAS.md`](PROTOCOLO_BENCHMARK_SLM_ESPECIALIDADE_AMOSTRAS.md).

| Fase | Arquivo | n casos |
|------|---------|--------:|
| Fase 1 | `fixed_samples/phase1_screening/sample_120_specialty.csv` | 120 |
| Fase 2 | `fixed_samples/phase2_deep_dive/sample_50_specialty.csv` | 50 |

## Fase 1 — triagem (`phase1_screening`)

- **120 × 5** inferências por modelo  
- `temperature=0.2`, `top_p=0.95`, `n_predict=64`, `force_json_object=true`  
- Saída esperada: JSON `{"specialty": "<nome da lista>"}` ou abstencao **somente** `{"specialty": ""}` (nao conta como alucinacao)  
- Métricas por modelo: `valid_json_rate`, `valid_specialty_rate`, `abstention_rate`, `hallucination_rate`, `accuracy`, `macro_f1`, `weighted_f1` (predicao = moda das 5 runs), `exact_consensus_count`, `consistency_jaccard_mean`, latência p50/p95, RAM/VRAM

## Fase 2 — análise (`phase2_deep_dive`)

- **50 × 10** inferências, **dois modelos** escolhidos na fase 1  
- `temperature=0.7`  
- Métricas supervisionadas (predição = **moda** das 10 runs): accuracy, macro-F1, weighted-F1, matriz de confusão, recall por classe (via `confusion_matrix.csv`)

## Modelos (fase 1)

Ver `teleconsultations/slm_benchmark_specialty_config.json`. Docker: `docker-compose.slm-benchmark.yml` (portas 8080–8084).

Marcar finalistas em `phases.phase2_deep_dive.model_ids` ou usar `--models id1,id2`.

## Prompt e envelope (chat)

| Termo | Significado |
|-------|-------------|
| **Conteúdo do prompt** | Único para todos: `system` (regras + 19 especialidades) + `user` (`primary_text`) |
| **Envelope (wrapper)** | Formatação de turnos chat; aplicada pelo **llama.cpp** via `POST /v1/chat/completions` e o template embutido em cada GGUF |
| **Implementação** | `teleconsultations/slm_benchmark_specialty_prompt.py` (`specialty_chat_json_v3`; legado `specialty_chat_v2`) |

Não há cinco textos de tarefa diferentes — só o **mesmo** conteúdo, com envelope nativo por backbone (Gemma, Qwen, Phi, Llama, TinyLlama).

Legado (ablação): `--prompt-version specialty_plain_v1` usa `/completion` sem envelope.

## Execução

```powershell
python scripts/run_slm_benchmark_specialty.py --phase phase1_screening --prepare-only
python scripts/run_slm_benchmark_specialty.py --phase phase1_screening --models qwen2.5_3b_q4 --save-raw
python scripts/run_slm_benchmark_specialty.py --phase phase2_deep_dive --models qwen2.5_3b_q4,phi3.5_mini_q4
```

## Artefatos

Raiz: `teleconsultations/processed/experiments/slm_benchmark_specialty/` — ver [README](../teleconsultations/processed/experiments/slm_benchmark_specialty/README.md).
