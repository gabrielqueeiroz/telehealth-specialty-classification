# Protocolo — Classificação de especialidade (Qwen 3B base vs +LoRA)

## Execução

```powershell
python scripts/run_qwen_specialty_downstream_eval.py --device cuda
```

Smoke (5 casos):

```powershell
python scripts/run_qwen_specialty_downstream_eval.py --max-samples 5 --device cuda
```

## LoRA reutilizado (sem novo treino)

- Config: `configs/lora/v2_lite_qwen25_3b.json`
- Adapter: `teleconsultations/processed/experiments/v2_latest_slm_lora/v2_lite_qwen25_3b_lora_full/adapter`
- Base HF: `Qwen/Qwen2.5-3B-Instruct` (QLoRA 4-bit, igual ao treino)

## Coorte de avaliação

- **v2-stable**: `registration_datetime >= 2025-01-01`, `completed`, `min_label_count=5`
- Holdout **temporal** (`test_size=0.2`) — apenas split **test** (~317 casos)
- Vocabulário fechado: 19 especialidades normalizadas

## Auditoria de leakage (reproduzida no runner)

- Snapshot: `data/internal/teleconsultations_internal.csv`
- Treino LoRA reproduzido no snapshot completo: ~1450 casos (inclui registros pré-2025)
- Casos de teste v2-stable no conjunto de treino reproduzido: **0** (`leakage_risk_flag=false`)

## Backbone vs benchmark CIAP

O benchmark semântico usou **GGUF Q4_K_M** (llama.cpp). Esta rodada usa **HF + 4-bit** para carregar o **mesmo adapter PEFT** — comparação justa base vs LoRA.

## Saídas (`teleconsultations/processed/experiments/qwen_specialty_downstream_<timestamp>/`)

- `experiment_meta.json`, `eval_panel.csv`
- `runs_detailed_{base,lora}.csv`, `aggregate_summary.csv`
- `confusion_matrix_*.csv`, `per_class_metrics_*.csv`
- `tabela_comparativa_base_vs_lora.tex`, `RELATORIO_DOWNSTREAM.md`
