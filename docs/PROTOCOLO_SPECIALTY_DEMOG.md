# Experimento especialidade + demografia (idade/sexo)

Coorte: `split_20260529_193236_demog` (mesmo holdout 350 treino / 1315 teste).

## Fonte demográfica

- `data/internal/patients_internal.csv`
- Join: `teleconsultation_id` → `patient_id` → `patients.doc_id`
- Campos: `identification_dateofbirth`, `identification_sexo`
- Cobertura no holdout: idade ~99,5%, sexo 100%

## Tratamento por pipeline

| Pipeline | Texto clínico | CIAP (regex) | Demografia |
|----------|---------------|--------------|------------|
| Qwen 7B / Qwen 3B LoRA | `primary_text_slm` = prefixo `Idade: … Sexo: …` + `primary_text` | — | no prompt |
| TF-IDF + RF (este experimento) | TF-IDF(`primary_text`) | **não** | `patient_age` + one-hot `patient_sex` (5 features) |

## Configs

- `configs/lora/specialty_random_holdout_demog/qwen2.5_3b.json`
- `configs/lora/specialty_random_holdout_demog/qwen2.5_7b.json`
- `configs/lora/specialty_random_holdout_demog/tfidf_rf.json`

## Scripts

```powershell
# 1) Gerar coorte enriquecida (se ainda não existir)
python scripts/enrich_cohort_with_demographics.py

# 2) TF-IDF + RF
python scripts/run_specialty_tfidf_rf_holdout.py `
  --config configs/lora/specialty_random_holdout_demog/tfidf_rf.json

# 3) Qwen 7B GGUF (Docker + servidor na 8084)
docker compose -f docker-compose.slm-benchmark.yml --profile qwen7b up -d
python scripts/eval_specialty_base_gguf_holdout.py `
  --holdout-config configs/lora/specialty_random_holdout_demog/qwen2.5_7b.json `
  --output-dir teleconsultations/processed/experiments/specialty_base_random_holdout_demog

# 4) Qwen 3B QLoRA (retreino obrigatório — ~2h)
python teleconsultations/train_lora_hf.py `
  --config configs/lora/specialty_random_holdout_demog/qwen2.5_3b.json `
  --mode full
```

Suite: `scripts/run_specialty_demog_benchmark_suite.ps1`

## Resultados (2026-06-02)

| Pipeline | Status | Accuracy | Macro-F1 | Fallback | p50 ms |
|----------|--------|----------|----------|----------|--------|
| **TF-IDF+RF texto+demog (sem CIAP)** | concluído | **73,1%** | **0,659** | 59,8% | 68 |
| TF-IDF+RF texto+CIAP (sem demog) | ref. anterior | 72,2% | 0,607 | 61,7% | 53 |
| TF-IDF+RF texto+CIAP+demog | exploração c/ CIAP | 73,2% | 0,643 | 60,4% | 63 |
| Qwen 7B + demog | concluído | 76,9% | 0,626 | 0,3% | 371 |
| Qwen 3B LoRA + demog | concluído | **75,6%** | **0,638** | 1,1% | 2984 |

> A variante demog-only (13,8%) foi um erro de configuração (`use_text=false`); não reflete a intenção do experimento.

Artefatos:
- RF: `specialty_rf_random_holdout_demog/specialty_rh_demog_text_rf_metrics.json`
- Qwen 7B: `specialty_base_random_holdout_demog/specialty_rh_demog_qwen25_7b_base_metrics.json`
- Qwen 3B LoRA: `specialty_lora_random_holdout_demog/specialty_rh_demog_qwen25_3b_lora_full_metrics.json`
