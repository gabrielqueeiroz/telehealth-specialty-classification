# Resultados finais dos pipelines experimentais — classificação de especialidade

> **Atualização de apresentação:** após a decisão metodológica de reter o baseline clássico como TF-IDF sobre `primary_text` + Random Forest (sem bloco de indicadores CIAP e sem fallback), esta tabela consolidada aponta para [`../specialty_rf_random_holdout/tfidf_rf_final/metrics.json`](../specialty_rf_random_holdout/tfidf_rf_final/metrics.json). Os JSON originais de holdout dos SLMs **não** foram recalculados. O artefato histórico `specialty_rh_tfidf_rf_metrics.json` permanece só como proveniência e **não** entra na comparação principal. A promoção do baseline textual é uma decisão de escopo metodológico, não um critério de desempenho.

Documento consolidado para o capítulo de **Resultados e Discussão** da dissertação.

**Escopo:** cinco pipelines no protocolo **random holdout estratificado** (`split_20260529_193236`), **14 classes elegíveis**, **n=1.315** casos de teste (350 treino para RF e QLoRA).

**CSV consolidado:** [`pipelines_final_aggregate.csv`](pipelines_final_aggregate.csv)  
**Análise por especialidade:** [`ANALISE_POR_ESPECIALIDADE.md`](ANALISE_POR_ESPECIALIDADE.md)  
**Viabilidade operacional:** [`VIABILIDADE_OPERACIONAL.md`](VIABILIDADE_OPERACIONAL.md)

---

## 1. Configuração experimental comum

| Item | Valor |
|------|-------|
| Tarefa | Classificação de especialidade a partir de `primary_text` |
| Coorte | v2-stable (registro ≥ 2025-01-01, `completed`, `min_label_count=5`) |
| Split | `split_20260529_193236` — holdout estratificado por especialidade |
| Treino | 350 casos (25/c classe elegível, `min_class_n=30`) |
| Teste | **1.315 casos** |
| Classes no holdout | **14** (excluídas 5 classes raras — ver `cohort_random_holdout/.../vocabulario_14_elegiveis.json`) |
| Prompt SLM | `specialty_chat_json_v3` |
| Métricas | Accuracy, macro-F1, weighted-F1 sobre o conjunto de teste |

### Pipelines

| Pipeline | Tipo | Detalhe |
|----------|------|---------|
| **TF-IDF + Random Forest** | Clássico | TF-IDF de `primary_text` only; Random Forest; decisão argmax; sem bloco CIAP |
| **Gemma-2-2B + QLoRA** | SLM fine-tuned | QLoRA r=16, α=32, 2 épocas, base 4-bit NF4 |
| **Phi-3.5-mini + QLoRA** | SLM fine-tuned | Mesmo protocolo QLoRA |
| **Qwen2.5-3B + QLoRA** | SLM fine-tuned | Mesmo protocolo QLoRA |
| **Qwen2.5-7B-Instruct** | SLM baseline | GGUF Q4_K_M via llama.cpp, **sem** QLoRA |

---

## 2. Tabela consolidada final

Accuracy / macro-F1 / weighted-F1 do RF: `tfidf_rf_final/metrics.json`. SLMs: JSON originais de holdout.

| pipeline_name | accuracy | macro_f1 | weighted_f1 | precision_macro | recall_macro |
|---------------|----------|----------|-------------|-----------------|--------------|
| Qwen2.5-7B-Instruct (baseline, sem QLoRA) | **0,776** | **0,640** | **0,792** | não encontrado | não encontrado |
| TF-IDF + Random Forest | 0,742 | 0,624 | 0,755 | 0,594 | 0,705 |
| Qwen2.5-3B + QLoRA | 0,741 | 0,626 | 0,767 | não encontrado | não encontrado |
| Gemma-2-2B + QLoRA | 0,697 | 0,612 | 0,743 | não encontrado | não encontrado |
| Phi-3.5-mini + QLoRA | 0,641 | 0,504 | 0,670 | não encontrado | não encontrado |

### Métricas complementares (quando disponíveis)

O artefato retido `tfidf_rf_final/metrics.json` não registra `critical_recall_macro` nem latência de inferência. As latências SLM abaixo vêm dos JSON originais de holdout.

| pipeline_name | critical_recall_macro | latency_p50 (ms) | latency_p95 (ms) | experiment_id |
|---------------|----------------------:|-----------------:|-----------------:|---------------|
| Qwen2.5-7B baseline | 0,610 | 339 | 539 | `specialty_rh_qwen25_7b_base` |
| Qwen2.5-3B + QLoRA | 0,654 | 2.779 | 3.762 | `specialty_rh_qwen25_3b_lora` |
| TF-IDF + RF | — | — | — | `tfidf_rf_final` |
| Gemma-2-2B + QLoRA | 0,635 | 10.953 | 11.380 | `specialty_rh_gemma2_2b_lora` |
| Phi-3.5-mini + QLoRA | 0,558 | 1.688 | 2.435 | `specialty_rh_phi35_mini_lora` |

`critical_recall_macro`: média de recall nas classes Cardiologia, Neurologia Adulto e Neurologia Pediátrica.

---

## 3. Ranking final

### Por macro-F1

| Posição | Pipeline | macro_f1 |
|---------|----------|----------|
| 1 | Qwen2.5-7B-Instruct (baseline) | **0,640** |
| 2 | Qwen2.5-3B + QLoRA | 0,626 |
| 3 | TF-IDF + Random Forest | 0,624 |
| 4 | Gemma-2-2B + QLoRA | 0,612 |
| 5 | Phi-3.5-mini + QLoRA | 0,504 |

### Por accuracy

| Posição | Pipeline | accuracy |
|---------|----------|----------|
| 1 | Qwen2.5-7B-Instruct (baseline) | **0,776** |
| 2 | TF-IDF + Random Forest | 0,742 |
| 3 | Qwen2.5-3B + QLoRA | 0,741 |
| 4 | Gemma-2-2B + QLoRA | 0,697 |
| 5 | Phi-3.5-mini + QLoRA | 0,641 |

---

## 4. Comparação com benchmark SLM (Fase 2)

**Referência:** benchmark zero-shot, Fase 2 deep dive ([`PHASE2_DEEP_DIVE.md`](../slm_benchmark_specialty/PHASE2_DEEP_DIVE.md)) — **n=50**, **19 classes**, T=0,7, 10 runs/caso, predição = moda.

**Atenção:** o holdout dos pipelines usa **n=1.315** e **14 classes**. Os deltas abaixo são **indicativos**, não comparação pareada.

### 4.1 Pipelines QLoRA vs. benchmark zero-shot (macro-F1)

| Modelo | Benchmark F2 (base) | Pipeline QLoRA (holdout) | Δ macro-F1 | Δ accuracy |
|--------|--------------------:|-------------------------:|-----------:|-----------:|
| Qwen2.5-3B | 0,556 | **0,626** | **+0,071** | +0,121 |
| Gemma-2-2B | 0,543 | **0,612** | **+0,069** | +0,037 |
| Phi-3.5-mini | 0,574 | 0,504 | **−0,070** | −0,039 |

### 4.2 Baseline 7B vs. benchmark

| | Benchmark F2 | Pipeline holdout (GGUF) | Δ |
|--|-------------:|------------------------:|--:|
| macro-F1 | 0,784 | 0,640 | −0,143 |
| accuracy | 0,840 | 0,776 | −0,064 |

O 7B no holdout (14 classes, n=1.315) fica abaixo do benchmark (19 classes, n=50) — reflexo de amostra, vocabulário e dificuldade operacional distintos, não necessariamente degradação do modelo.

### 4.3 Ganho QLoRA vs. base no **mesmo holdout** (comparação pareada)

Esta é a métrica mais adequada para avaliar o **efeito do fine-tuning**.

| Modelo | Base (holdout) | QLoRA (holdout) | Δ macro-F1 | Δ accuracy |
|--------|---------------:|----------------:|-----------:|-----------:|
| **Qwen2.5-3B** | 0,469 / 57,6% | **0,626 / 74,1%** | **+0,157** | **+16,4 pp** |
| **Gemma-2-2B** | 0,565 / 71,9% | 0,612 / 69,7% | +0,047 | −2,3 pp |
| **Phi-3.5-mini** | 0,509 / 64,0% | 0,504 / 64,1% | −0,005 | +0,2 pp |

**Maior ganho absoluto com QLoRA:** Qwen2.5-3B (+0,157 macro-F1).

---

## 5. Principais observações

### Melhor pipeline global

**Qwen2.5-7B-Instruct (baseline GGUF, sem QLoRA)** lidera em accuracy (77,6%) e macro-F1 (0,640), com latência p50 de 339 ms no holdout original.

### Qualidade com modelo menor

**Qwen2.5-3B + QLoRA** aproxima-se do 7B (macro-F1 0,626 vs. 0,640; accuracy 74,1% vs. 77,6%) com modelo menor e ganho sobre o base no mesmo holdout (+0,157 F1). Trade-off: latência p50 ~2,8 s (inferência HF com adapter).

O baseline clássico retido é **TF-IDF + Random Forest** sobre `primary_text` (accuracy 0,742; macro-F1 0,624). McNemar contra o 7B: ver [`../specialty_rf_random_holdout/tfidf_rf_final/mcnemar_g2_g4.json`](../specialty_rf_random_holdout/tfidf_rf_final/mcnemar_g2_g4.json).

### Maior ganho com QLoRA

**Qwen2.5-3B:** +0,157 macro-F1 e +16,4 pp de accuracy vs. base no mesmo holdout.

### Comportamentos inesperados

1. **Phi-3.5-mini:** QLoRA **não melhorou** o base no holdout (ΔF1 ≈ 0); no benchmark zero-shot era o 2º melhor entre modelos ≤7B.
2. **Gemma-2-2B:** QLoRA **aumentou macro-F1** (+0,047) mas **reduziu accuracy** (−2,3 pp) — possível troca de erros entre classes frequentes e raras.
3. **Gemma latência:** p50 de **10,9 s** no holdout com QLoRA — ordens de magnitude acima dos demais SLMs.
4. **7B benchmark vs. holdout:** F1 superior no benchmark (0,784) que no holdout (0,640) — avaliações não são diretamente comparáveis (n, classes, split).

### Síntese para discussão

| Objetivo | Pipeline |
|----------|----------|
| Máxima qualidade preditiva no holdout | Qwen2.5-7B baseline |
| Qualidade com modelo menor + fine-tuning | Qwen2.5-3B + QLoRA |
| Baseline clássico textual | TF-IDF + RF (`primary_text` only) |

---

## 6. Arquivos de referência

### Documento e CSV consolidado

| Arquivo | Conteúdo |
|---------|----------|
| **`PIPELINES_RESULTADOS_FINAIS.md`** | Este documento |
| **`pipelines_final_aggregate.csv`** | Tabela principal + deltas (CSV) |

### Métricas por pipeline

| Pipeline | Arquivo de métricas |
|----------|---------------------|
| TF-IDF + RF (retido) | `teleconsultations/processed/experiments/specialty_rf_random_holdout/tfidf_rf_final/metrics.json` |
| Gemma QLoRA | `teleconsultations/processed/experiments/specialty_lora_random_holdout/specialty_rh_gemma2_2b_lora_full_metrics.json` |
| Phi QLoRA | `teleconsultations/processed/experiments/specialty_lora_random_holdout/specialty_rh_phi35_mini_lora_full_metrics.json` |
| Qwen3B QLoRA | `teleconsultations/processed/experiments/specialty_lora_random_holdout/specialty_rh_qwen25_3b_lora_full_metrics.json` |
| Qwen7B baseline | `teleconsultations/processed/experiments/specialty_base_random_holdout/specialty_rh_qwen25_7b_base_metrics.json` |

O JSON `specialty_rh_tfidf_rf_metrics.json` é proveniência de uma iteração anterior (TF-IDF + indicadores CIAP extraídos do texto) e não faz parte da comparação retida.

### Bases pareadas (pré-QLoRA, mesmo holdout)

| Modelo | Arquivo |
|--------|---------|
| Gemma base | `specialty_base_random_holdout/specialty_rh_gemma2_2b_base_metrics.json` |
| Phi base | `specialty_base_random_holdout/specialty_rh_phi35_mini_base_metrics.json` |
| Qwen3B base | `specialty_base_random_holdout/specialty_rh_qwen25_3b_base_metrics.json` |

### Predições e artefatos auxiliares

Predições com texto clínico não são publicadas. McNemar do RF retido: `tfidf_rf_final/mcnemar_g2_g4.json`.

### Split, vocabulário e configuração

| Arquivo | Conteúdo |
|---------|----------|
| `teleconsultations/processed/experiments/cohort_random_holdout/split_20260529_193236/cohort_train.csv` | Treino (350; privado) |
| `teleconsultations/processed/experiments/cohort_random_holdout/split_20260529_193236/cohort_test.csv` | Teste (1.315; privado) |
| `.../vocabulario_14_elegiveis.json` | 14 classes do holdout |
| `configs/lora/specialty_random_holdout/*.json` | Hiperparâmetros QLoRA por modelo |
| `configs/lora/specialty_random_holdout/tfidf_rf_text_only.json` | Configuração do baseline textual |

### Benchmark SLM (referência zero-shot)

| Arquivo | Conteúdo |
|---------|----------|
| [`../slm_benchmark_specialty/PHASE2_DEEP_DIVE.md`](../slm_benchmark_specialty/PHASE2_DEEP_DIVE.md) | Resultados Fase 2 |
| `../slm_benchmark_specialty/phase2_aggregate_all_models.csv` | Métricas benchmark |

### Tabela comparativa existente e script

| Arquivo | Conteúdo |
|---------|----------|
| `docs/tabela_specialty_rh_lora_vs_base.md` | Tabela resumida LoRA vs base |
| `scripts/build_specialty_rh_comparison_table.py` | Regenera tabela MD |
| `scripts/export_pipelines_final_summary.py` | Regenera CSV consolidado |

```powershell
python scripts/export_pipelines_final_summary.py
python scripts/build_specialty_rh_comparison_table.py
```

---

## 7. Tabela LaTeX (opcional)

```latex
\begin{table}[htbp]
  \centering
  \caption{Resultados finais dos pipelines de classificação de especialidade (holdout $n=1.315$, 14 classes).}
  \label{tab:pipelines-finais}
  \small
  \begin{tabular}{lrrr}
    \toprule
    Pipeline & Acc. & Macro-F1 & Weighted-F1 \\
    \midrule
    Qwen2.5-7B (baseline) & 0,776 & 0,640 & 0,792 \\
    TF-IDF + RF           & 0,742 & 0,624 & 0,755 \\
    Qwen2.5-3B + QLoRA    & 0,741 & 0,626 & 0,767 \\
    Gemma-2-2B + QLoRA    & 0,697 & 0,612 & 0,743 \\
    Phi-3.5-mini + QLoRA  & 0,641 & 0,504 & 0,670 \\
    \bottomrule
  \end{tabular}
\end{table}
```
