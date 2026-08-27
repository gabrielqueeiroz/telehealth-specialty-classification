# Análise por especialidade — pipelines finais

> **Public portfolio note:** Numeric per-class tables were **not** edited. The RF note below refers to an earlier holdout RF run. The retained TF-IDF-only baseline uses `tfidf_rf_final/per_class.csv`. Confidence-threshold fallback is not part of the current methodology.

Documento consolidado para a subseção **Análise por especialidade** do capítulo de Resultados e Discussão.

Documento consolidado para a subseção **Análise por especialidade** do capítulo de Resultados e Discussão.

**Protocolo:** holdout estratificado `split_20260529_193236`, **14 classes**, **n=1.315** teste.  
**Métricas:** `sklearn.metrics.classification_report` por classe (precision, recall, F1, support).

**CSVs gerados:** [`per_class_all_pipelines.csv`](per_class_all_pipelines.csv) · [`f1_by_specialty_wide.csv`](f1_by_specialty_wide.csv) · [`specialty_rankings.csv`](specialty_rankings.csv) · [`qlora_delta_f1_by_specialty.csv`](qlora_delta_f1_by_specialty.csv)

**Nota RF:** P/R/F1 por classe usam `y_pred_model` (top-1 do classificador). O `fallback_rate` global (61,7%) refere-se à regra de confiança `y_pred_threshold`.

---

## 1. Tabela por especialidade

### Qwen2.5-7B baseline

| Especialidade | Precision | Recall | F1 | Support |
|---------------|----------:|-------:|---:|--------:|
| Cardiologia | 0,987 | 0,643 | 0,779 | 227 |
| Cirurgia Geral | 0,551 | 0,538 | 0,545 | 130 |
| Dermatologia | 0,968 | 0,938 | 0,953 | 290 |
| Endocrinologia | 0,868 | 0,902 | 0,885 | 51 |
| Gastroenterologia | 0,222 | 1,000 | 0,364 | 16 |
| Mastologia | 0,500 | 1,000 | 0,667 | 10 |
| Nefrologia | 0,857 | 0,947 | 0,900 | 19 |
| Neurologia Adulto | 0,527 | 0,879 | 0,659 | 33 |
| Neurologia Pediátrica | 0,795 | 0,307 | 0,443 | 101 |
| Oftalmologia | 0,976 | 0,932 | 0,954 | 266 |
| Ortopedia e Traumatologia | 0,891 | 0,845 | 0,868 | 97 |
| Pediatria | 0,400 | 0,571 | 0,471 | 49 |
| Pneumologia | 0,700 | 0,933 | 0,800 | 15 |
| Psiquiatria | 0,190 | 1,000 | 0,319 | 11 |

### Qwen2.5-3B + QLoRA

| Especialidade | Precision | Recall | F1 | Support |
|---------------|----------:|-------:|---:|--------:|
| Cardiologia | 0,887 | 0,692 | 0,777 | 227 |
| Cirurgia Geral | 0,625 | 0,654 | 0,639 | 130 |
| Dermatologia | 0,978 | 0,755 | 0,852 | 290 |
| Endocrinologia | 0,878 | 0,843 | 0,860 | 51 |
| Gastroenterologia | 0,288 | 0,938 | 0,441 | 16 |
| Mastologia | 0,313 | 1,000 | 0,476 | 10 |
| Nefrologia | 0,857 | 0,947 | 0,900 | 19 |
| Neurologia Adulto | 0,500 | 0,697 | 0,582 | 33 |
| Neurologia Pediátrica | 0,829 | 0,574 | 0,678 | 101 |
| Oftalmologia | 0,982 | 0,808 | 0,887 | 266 |
| Ortopedia e Traumatologia | 0,683 | 0,887 | 0,771 | 97 |
| Pediatria | 0,213 | 0,408 | 0,280 | 49 |
| Pneumologia | 0,778 | 0,933 | 0,848 | 15 |
| Psiquiatria | 0,250 | 1,000 | 0,400 | 11 |

### Gemma-2-2B + QLoRA

| Especialidade | Precision | Recall | F1 | Support |
|---------------|----------:|-------:|---:|--------:|
| Cardiologia | 0,905 | 0,586 | 0,711 | 227 |
| Cirurgia Geral | 0,500 | 0,254 | 0,337 | 130 |
| Dermatologia | 0,970 | 0,772 | 0,860 | 290 |
| Endocrinologia | 0,849 | 0,882 | 0,865 | 51 |
| Gastroenterologia | 0,125 | 0,750 | 0,214 | 16 |
| Mastologia | 0,278 | 1,000 | 0,435 | 10 |
| Nefrologia | 0,938 | 0,789 | 0,857 | 19 |
| Neurologia Adulto | 0,571 | 0,606 | 0,588 | 33 |
| Neurologia Pediátrica | 0,727 | 0,713 | 0,720 | 101 |
| Oftalmologia | 0,966 | 0,842 | 0,900 | 266 |
| Ortopedia e Traumatologia | 0,863 | 0,845 | 0,854 | 97 |
| Pediatria | 0,414 | 0,490 | 0,449 | 49 |
| Pneumologia | 0,500 | 0,800 | 0,615 | 15 |
| Psiquiatria | 0,667 | 0,909 | 0,769 | 11 |

### Phi-3.5-mini + QLoRA

| Especialidade | Precision | Recall | F1 | Support |
|---------------|----------:|-------:|---:|--------:|
| Cardiologia | 0,955 | 0,555 | 0,702 | 227 |
| Cirurgia Geral | 0,444 | 0,092 | 0,153 | 130 |
| Dermatologia | 0,955 | 0,803 | 0,873 | 290 |
| Endocrinologia | 0,469 | 0,902 | 0,617 | 51 |
| Gastroenterologia | 0,218 | 0,750 | 0,338 | 16 |
| Mastologia | 0,538 | 0,700 | 0,609 | 10 |
| Nefrologia | 0,286 | 0,316 | 0,300 | 19 |
| Neurologia Adulto | 0,360 | 0,545 | 0,434 | 33 |
| Neurologia Pediátrica | 0,652 | 0,574 | 0,611 | 101 |
| Oftalmologia | 0,986 | 0,820 | 0,895 | 266 |
| Ortopedia e Traumatologia | 0,450 | 0,701 | 0,548 | 97 |
| Pediatria | 0,365 | 0,388 | 0,376 | 49 |
| Pneumologia | 0,520 | 0,867 | 0,650 | 15 |
| Psiquiatria | 0,350 | 0,636 | 0,452 | 11 |

### TF-IDF + Random Forest

| Especialidade | Precision | Recall | F1 | Support |
|---------------|----------:|-------:|---:|--------:|
| Cardiologia | 0,848 | 0,665 | 0,746 | 227 |
| Cirurgia Geral | 0,658 | 0,754 | 0,703 | 130 |
| Dermatologia | 0,866 | 0,803 | 0,834 | 290 |
| Endocrinologia | 0,391 | 0,490 | 0,435 | 51 |
| Gastroenterologia | 0,435 | 0,625 | 0,513 | 16 |
| Mastologia | 0,667 | 1,000 | 0,800 | 10 |
| Nefrologia | 0,545 | 0,947 | 0,692 | 19 |
| Neurologia Adulto | 0,279 | 0,364 | 0,316 | 33 |
| Neurologia Pediátrica | 0,681 | 0,634 | 0,656 | 101 |
| Oftalmologia | 0,942 | 0,853 | 0,895 | 266 |
| Ortopedia e Traumatologia | 0,865 | 0,660 | 0,749 | 97 |
| Pediatria | 0,309 | 0,347 | 0,327 | 49 |
| Pneumologia | 0,255 | 0,867 | 0,394 | 15 |
| Psiquiatria | 0,308 | 0,727 | 0,432 | 11 |

---

## 2. Ranking por especialidade

F1 por pipeline e melhor/pior modelo (ver [`specialty_rankings.csv`](specialty_rankings.csv)).

| Especialidade | Support | Melhor pipeline | F1 | Pior pipeline | F1 | F1 médio |
|---------------|--------:|-----------------|---:|---------------|---:|---------:|
| Oftalmologia | 266 | Qwen2.5-7B baseline | 0,954 | Qwen2.5-3B QLoRA | 0,887 | 0,906 |
| Dermatologia | 290 | Qwen2.5-7B baseline | 0,953 | TF-IDF + RF | 0,834 | 0,874 |
| Ortopedia e Traumatologia | 97 | Qwen2.5-7B baseline | 0,868 | Phi QLoRA | 0,548 | 0,758 |
| Cardiologia | 227 | Qwen2.5-7B baseline | 0,779 | Phi QLoRA | 0,702 | 0,743 |
| Endocrinologia | 51 | Qwen2.5-7B baseline | 0,885 | TF-IDF + RF | 0,435 | 0,732 |
| Nefrologia | 19 | Qwen2.5-7B / Qwen3B QLoRA | 0,900 | Phi QLoRA | 0,300 | 0,730 |
| Pneumologia | 15 | Qwen2.5-3B QLoRA | 0,848 | TF-IDF + RF | 0,394 | 0,662 |
| Neurologia Pediátrica | 101 | Gemma QLoRA | 0,720 | Qwen2.5-7B baseline | 0,443 | 0,622 |
| Mastologia | 10 | TF-IDF + RF | 0,800 | Gemma QLoRA | 0,435 | 0,597 |
| Neurologia Adulto | 33 | Qwen2.5-7B baseline | 0,659 | TF-IDF + RF | 0,316 | 0,516 |
| Cirurgia Geral | 130 | TF-IDF + RF | 0,703 | Phi QLoRA | 0,153 | 0,475 |
| Psiquiatria | 11 | Gemma QLoRA | 0,769 | Qwen2.5-7B baseline | 0,319 | 0,474 |
| Pediatria | 49 | Qwen2.5-7B baseline | 0,471 | Qwen2.5-3B QLoRA | 0,280 | 0,380 |
| Gastroenterologia | 16 | TF-IDF + RF | 0,513 | Gemma QLoRA | 0,214 | 0,374 |

### F1 por pipeline (visão ampla)

| Especialidade | Qwen7B | Qwen3B QLoRA | Gemma QLoRA | Phi QLoRA | TF-IDF+RF |
|---------------|-------:|-------------:|------------:|----------:|----------:|
| Oftalmologia | **0,954** | 0,887 | 0,900 | 0,895 | 0,895 |
| Dermatologia | **0,953** | 0,852 | 0,860 | 0,873 | 0,834 |
| Ortopedia | **0,868** | 0,771 | 0,854 | 0,548 | 0,749 |
| Cardiologia | **0,779** | 0,777 | 0,711 | 0,702 | 0,746 |
| Endocrinologia | **0,885** | 0,860 | 0,865 | 0,617 | 0,435 |
| Nefrologia | **0,900** | **0,900** | 0,857 | 0,300 | 0,692 |
| Pneumologia | 0,800 | **0,848** | 0,615 | 0,650 | 0,394 |
| Neuro Pediátrica | 0,443 | 0,678 | **0,720** | 0,611 | 0,656 |
| Mastologia | 0,667 | 0,476 | 0,435 | 0,609 | **0,800** |
| Neuro Adulto | **0,659** | 0,582 | 0,588 | 0,434 | 0,316 |
| Cirurgia Geral | 0,545 | 0,639 | 0,337 | 0,153 | **0,703** |
| Psiquiatria | 0,319 | 0,400 | **0,769** | 0,452 | 0,432 |
| Pediatria | **0,471** | 0,280 | 0,449 | 0,376 | 0,327 |
| Gastroenterologia | 0,364 | 0,441 | 0,214 | 0,338 | **0,513** |

---

## 3. Especialidades mais fáceis

Ordenadas por **F1 médio** entre os 5 pipelines (maior = mais fácil).

| Posição | Especialidade | F1 médio | Support | Observação |
|---------|---------------|----------|--------:|------------|
| 1 | Oftalmologia | 0,906 | 266 | Todos os pipelines ≥ 0,89 |
| 2 | Dermatologia | 0,874 | 290 | Alta frequência; bom desempenho geral |
| 3 | Ortopedia e Traumatologia | 0,758 | 97 | Phi QLoRA destoa (0,55) |
| 4 | Cardiologia | 0,743 | 227 | Erros principalmente vs. Cirurgia Geral |
| 5 | Endocrinologia | 0,732 | 51 | RF muito abaixo dos SLMs |

---

## 4. Especialidades mais difíceis

| Posição | Especialidade | F1 médio | Support | Observação |
|---------|---------------|----------|--------:|------------|
| 1 | Gastroenterologia | 0,374 | 16 | Baixo suporte; alta confusão com Cirurgia Geral |
| 2 | Pediatria | 0,380 | 49 | Nenhum pipeline ≥ 0,48 |
| 3 | Psiquiatria | 0,474 | 11 | Alta variância (0,32–0,77) |
| 4 | Cirurgia Geral | 0,475 | 130 | Phi colapsa (F1 0,15); Qwen3B QLoRA melhor SLM |
| 5 | Neurologia Adulto | 0,516 | 33 | RF pior (0,32); confusão com Neuro Pediátrica |

---

## 5. Principais padrões de confusão

Extraídos das matrizes de confusão ([`confusion_matrix_<pipeline>.csv`](.)).

### Transversais (≥ 2 pipelines)

| Par confundido | Exemplos (pipeline) | Comentário |
|----------------|---------------------|------------|
| **Cardiologia → Cirurgia Geral** | Qwen7B (54), Qwen3B (42), RF (27), Gemma (32), Phi (15) | Risco cirúrgico / encaminhamento cirúrgico no texto |
| **Cirurgia Geral → Gastroenterologia** | Qwen7B (50), Qwen3B (27), Gemma (69), Phi (35) | Sintomas abdominais / cirurgia digestiva |
| **Neurologia Pediátrica → Pediatria** | Qwen7B (25), Qwen3B (19), RF (15), Phi (7) | Sobreposição clínica neuro-pediátrica |
| **Neurologia Pediátrica → Psiquiatria** | Qwen7B (37), Qwen3B (18), RF (8), Phi (8) | Comportamento / TEA / crises |
| **Neurologia Pediátrica ↔ Neurologia Adulto** | Qwen7B, RF, Gemma | Faixa etária mal inferida do texto |
| **Ortopedia → Neurologia Adulto** | Qwen7B (12), Phi (8), RF | Dor/limitação motora ambígua |
| **Dermatologia → Pediatria** | Qwen3B (38), Gemma (15) | Lesões de pele em crianças |

### Específicos de pipeline

| Pipeline | Confusão dominante adicional |
|----------|------------------------------|
| Phi QLoRA | Cirurgia Geral → Ortopedia (44); Cardiologia → Ortopedia (23) |
| Gemma QLoRA | Cirurgia Geral → Gastroenterologia (55% dos erros da classe) |
| TF-IDF + RF | Cardiologia → Pneumologia (28); Dermatologia ↔ Cardiologia |

*Neurocirurgia não integra o holdout de 14 classes.*

---

## 6. Principais observações

### Especialidades onde QLoRA mais ajudou (ΔF1 base → QLoRA, mesmo holdout)

| Modelo | Especialidade | F1 base | F1 QLoRA | ΔF1 |
|--------|---------------|--------:|---------:|----:|
| **Qwen2.5-3B** | Cirurgia Geral | 0,122 | 0,639 | **+0,517** |
| **Qwen2.5-3B** | Pneumologia | 0,375 | 0,848 | **+0,473** |
| **Qwen2.5-3B** | Neurologia Pediátrica | 0,311 | 0,678 | **+0,368** |
| **Qwen2.5-3B** | Ortopedia | 0,463 | 0,771 | **+0,308** |
| **Qwen2.5-3B** | Psiquiatria | 0,171 | 0,400 | **+0,229** |
| Gemma-2-2B | Psiquiatria | 0,563 | 0,769 | +0,207 |
| Gemma-2-2B | Nefrologia | 0,691 | 0,857 | +0,166 |
| Phi-3.5-mini | — | — | — | **sem ganho relevante** (ΔF1 máx. +0,034) |

O QLoRA no Qwen3B compensa fraquezas do base em classes de suporte baixo/intermediário. Phi não se beneficia do fine-tuning neste protocolo.

### Especialidades onde RF foi competitivo

| Especialidade | F1 RF | Melhor SLM | Comentário |
|---------------|------:|------------|------------|
| **Cirurgia Geral** | **0,703** | 0,639 (Qwen3B) | RF lidera entre todos os pipelines |
| **Mastologia** | **0,800** | 0,667 (Qwen7B) | RF melhor; suporte n=10 |
| **Gastroenterologia** | **0,513** | 0,441 (Qwen3B) | RF lidera; n=16 |
| Neurologia Pediátrica | 0,656 | 0,720 (Gemma) | RF próximo dos SLMs |
| Cardiologia | 0,746 | 0,779 (Qwen7B) | RF 3º lugar, competitivo |

RF combina bem com classes cirúrgicas/gastro quando há sinais lexicais fortes, mas falha em Endocrinologia (0,435) e Neurologia Adulto (0,316).

### Classes sensíveis ao desbalanceamento

| Especialidade | Support | F1 std entre pipelines | Padrão |
|---------------|--------:|------------------------:|--------|
| Nefrologia | 19 | 0,255 | Phi colapsa (0,30) enquanto Qwen7B/3B atingem 0,90 |
| Endocrinologia | 51 | 0,199 | RF (0,435) vs. SLMs (0,62–0,89) |
| Cirurgia Geral | 130 | 0,227 | Phi 0,15 vs. RF 0,70 |
| Mastologia | 10 | 0,148 | Recall inflado (vários modelos = 1,0) com precision baixa |
| Psiquiatria | 11 | 0,172 | Gemma 0,77 vs. Qwen7B 0,32 |

Classes com **n < 20** (Mastologia, Psiquiatria, Gastroenterologia, Pneumologia, Nefrologia) apresentam maior variância e recalls extremos (1,0 com precision baixa), típico de desbalanceamento.

### Padrão precision/recall nos SLMs

Vários modelos (Qwen7B, Qwen3B, Gemma) exibem **recall alto e precision baixa** em Psiquiatria, Gastroenterologia e Mastologia — tendência a super-prever essas classes.

### Qwen7B e Neurologia Pediátrica

O melhor modelo global (Qwen7B) tem o **pior F1 relativo** em Neuro Pediátrica (0,443, recall 0,31) — principal oportunidade de melhoria do líder global.

---

## 7. Arquivos utilizados

### Predições (entrada)

| Pipeline | Arquivo | Coluna de predição |
|----------|---------|-------------------|
| Qwen2.5-7B baseline | `specialty_base_random_holdout/specialty_rh_qwen25_7b_base_predictions.csv` | `y_pred` |
| Qwen2.5-3B QLoRA | `specialty_lora_random_holdout/specialty_rh_qwen25_3b_lora_full_predictions.csv` | `y_pred` |
| Gemma-2-2B QLoRA | `specialty_lora_random_holdout/specialty_rh_gemma2_2b_lora_full_predictions.csv` | `y_pred` |
| Phi-3.5-mini QLoRA | `specialty_lora_random_holdout/specialty_rh_phi35_mini_lora_full_predictions.csv` | `y_pred` |
| TF-IDF + RF | `specialty_rf_random_holdout/specialty_rh_tfidf_rf_predictions.csv` | `y_pred_model` |

Base path: `teleconsultations/processed/experiments/`

### Bases pareadas (delta QLoRA)

| Modelo | Arquivo |
|--------|---------|
| Qwen3B base | `specialty_base_random_holdout/specialty_rh_qwen25_3b_base_predictions.csv` |
| Gemma base | `specialty_base_random_holdout/specialty_rh_gemma2_2b_base_predictions.csv` |
| Phi base | `specialty_base_random_holdout/specialty_rh_phi35_mini_base_predictions.csv` |

### Artefatos gerados (este documento)

| Arquivo | Conteúdo |
|---------|----------|
| **`ANALISE_POR_ESPECIALIDADE.md`** | Este documento |
| `per_class_all_pipelines.csv` | Tabela longa (70 linhas) |
| `per_class_<pipeline_key>.csv` | Métricas por pipeline |
| `f1_by_specialty_wide.csv` | F1 pivô por especialidade |
| `specialty_rankings.csv` | Melhor/pior pipeline por classe |
| `qlora_delta_f1_by_specialty.csv` | ΔF1 QLoRA vs. base |
| `confusion_matrix_<pipeline_key>.csv` | Matriz 14×14 por pipeline |
| `top_confusions_by_pipeline.csv` | Top confusões off-diagonal |
| `analysis_summary.json` | Resumo programático |

### Artefatos pré-existentes relacionados

| Arquivo | Conteúdo |
|---------|----------|
| `specialty_demog_comparison/per_class_*.csv` | Subconjunto (4 pipelines, variantes com/sem demog) |
| `specialty_demog_comparison/tabela_unificada_f1_por_classe.csv` | F1 pivô (sem Gemma/Phi) |
| `docs/tabela_specialty_rh_lora_vs_base.md` | Métricas globais LoRA vs base |

### Script de regeneração

```powershell
python scripts/export_per_specialty_analysis.py
```

### Documentos relacionados

- [`PIPELINES_RESULTADOS_FINAIS.md`](PIPELINES_RESULTADOS_FINAIS.md) — métricas globais
- [`../slm_benchmark_specialty/PHASE2_DEEP_DIVE.md`](../slm_benchmark_specialty/PHASE2_DEEP_DIVE.md) — benchmark zero-shot (19 classes, n=50)
