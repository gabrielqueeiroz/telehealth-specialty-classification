# Fase 2 — Deep dive / Aprofundamento do benchmark SLM (classificação de especialidade)

Documento consolidado para a subseção **Aprofundamento** (Fase 2) do capítulo de Resultados e Discussão.

**Gerado a partir dos artefatos em:** `teleconsultations/processed/experiments/slm_benchmark_specialty/`  
**Data dos runs de produção:** 2026-05-29 (UTC ~13:22–14:18)  
**CSV consolidado (4 modelos):** [`phase2_aggregate_all_models.csv`](phase2_aggregate_all_models.csv)

---

## 1. Configuração experimental

### Tarefa e saída

| Item | Valor |
|------|-------|
| Tarefa | Classificação de especialidade médica a partir de `primary_text` |
| Saída esperada | JSON `{"specialty": "<especialidade>"}` ou abstenção `{"specialty": ""}` |
| Prompt | `specialty_chat_json_v3` — mesmo conteúdo e envelope da Fase 1 |
| Implementação | `teleconsultations/slm_benchmark_specialty_prompt.py` |

### Coorte e amostra

| Item | Valor |
|------|-------|
| Coorte | **v2-stable**: registro ≥ 2025-01-01, `status=completed`, `min_label_count=5`, neurologia repartida |
| Casos elegíveis na coorte | 1.587 |
| Amostra Fase 2 | **50 casos** estratificados por `specialty_label` (`random_state=42`) |
| Arquivo da amostra | `fixed_samples/phase2_deep_dive/sample_50_specialty.csv` |
| Distribuição | `fixed_samples/phase2_deep_dive/sample_specialty_distribution.csv` |
| Classes | **19 especialidades** — `fixed_samples/vocabulario_19_especialidades.json` |

**Nota sobre a amostra:** painel menor e independente da Fase 1 (120 casos). Especialidades com mais casos na amostra: Dermatologia (7), Cardiologia (6), Oftalmologia (6). Classes raras com 1 caso: Estomaterapia, Medicina de Família e Comunidade, Neurocirurgia, Reumatologia Adulto, Reumatologia Pediátrica.

### Protocolo de inferência (Fase 2 / deep dive)

| Parâmetro | Valor | Δ em relação à Fase 1 |
|-----------|-------|------------------------|
| Fase | `phase2_deep_dive` | — |
| Casos | 50 | 120 → 50 |
| Runs por caso | **10** | 5 → 10 |
| **Total de inferências por modelo** | **500** (50 × 10) | 600 → 500 |
| Temperatura | **0.7** | 0.2 → 0.7 |
| top_p | 0.95 | igual |
| top_k | 40 | igual |
| n_predict | 64 | igual |
| force_json_object | true | igual |
| request_timeout_s | 120 | igual |
| Predição para métricas supervisionadas | **Moda** das 10 runs por caso | 5 → 10 runs |
| Artefato adicional | `confusion_matrix.csv` por modelo | não gerado na Fase 1 |

### Hardware de referência

| Componente | Especificação |
|------------|---------------|
| CPU | AMD Ryzen 7 5800H |
| GPU | NVIDIA RTX 3060 6 GB |
| RAM | 16 GB |

### Modelos avaliados (Fase 2)

Finalistas selecionados na triagem (Fase 1). Llama-3.2-3B e TinyLlama **não** participaram.

| model_id | Nome | GGUF | Run ID |
|----------|------|------|--------|
| `qwen2.5_7b_q4` | Qwen2.5-7B-Instruct | `Qwen2.5-7B-Instruct-Q4_K_M.gguf` | `20260529_131918` |
| `gemma2_2b_q4` | Gemma-2-2B-IT | `gemma-2-2b-it-Q4_K_M.gguf` | `20260529_132301` |
| `qwen2.5_3b_q4` | Qwen2.5-3B-Instruct | `Qwen2.5-3B-Instruct-Q4_K_M.gguf` | `20260529_132607` |
| `phi3.5_mini_q4` | Phi-3.5-mini-instruct | `Phi-3.5-mini-instruct-Q4_K_M.gguf` | `20260529_141248` |

---

## 2. Tabela principal da Fase 2

Métricas extraídas de `aggregate_summary.csv` (run de produção por modelo).

| model_id | model_name | accuracy | macro_f1 | weighted_f1 | valid_json_rate | parse_success_rate | valid_specialty_rate | abstention_rate | hallucination_rate | semantic_coverage_rate | consistency_jaccard_mean | exact_consensus_rate_mean | exact_consensus_count | failure_timeout_rate | latency_ms_mean | latency_ms_p50 | latency_ms_p95 | ram_mb_peak_mean | vram_mb_peak_mean | vram_mb_peak_max |
|----------|------------|----------|----------|-------------|-----------------|--------------------|-----------------------|-----------------|--------------------|------------------------|--------------------------|---------------------------|----------------------|----------------------|-----------------|----------------|----------------|------------------|-------------------|------------------|
| qwen2.5_7b_q4 | Qwen2.5-7B-Instruct | 0,840 | 0,784 | 0,826 | 1,000 | 1,000 | 0,998 | 0,002 | 0,000 | 0,998 | 0,975 | 0,940 | 47 | 0,000 | 247 | 224 | 406 | 174 | 5.859 | 5.940 |
| phi3.5_mini_q4 | Phi-3.5-mini-instruct | 0,680 | 0,574 | 0,654 | 1,000 | 1,000 | 0,960 | 0,040 | 0,000 | 0,960 | 0,857 | 0,680 | 34 | 0,000 | 541 | 767 | 938 | 174 | 4.952 | 4.953 |
| qwen2.5_3b_q4 | Qwen2.5-3B-Instruct | 0,620 | 0,556 | 0,606 | 1,000 | 1,000 | 0,988 | 0,012 | 0,000 | 0,988 | 0,818 | 0,620 | 31 | 0,000 | 131 | 118 | 210 | 174 | 3.085 | 3.085 |
| gemma2_2b_q4 | Gemma-2-2B-IT | 0,660 | 0,543 | 0,600 | 1,000 | 1,000 | 0,946 | 0,054 | 0,000 | 0,946 | 0,784 | 0,580 | 29 | 0,000 | 178 | 169 | 253 | 175 | 3.345 | 3.345 |

### Definições das métricas

As definições são as mesmas da Fase 1 (ver [`PHASE1_TRIAGEM_INICIAL.md`](PHASE1_TRIAGEM_INICIAL.md), seção 2). Na Fase 2, a predição final usa a **moda de 10 runs** com temperatura mais alta (0,7), o que reduz a expectativa de consenso exato entre runs, mas aproxima o comportamento de amostragem estocástica em produção.

---

## 3. Ranking dos modelos

### Por macro-F1

| Posição | Modelo | macro_f1 |
|---------|--------|----------|
| 1 | Qwen2.5-7B-Instruct | 0,784 |
| 2 | Phi-3.5-mini-instruct | 0,574 |
| 3 | Qwen2.5-3B-Instruct | 0,556 |
| 4 | Gemma-2-2B-IT | 0,543 |

### Por accuracy

1. Qwen2.5-7B (0,840) → 2. Phi (0,680) → 3. Gemma (0,660) → 4. Qwen2.5-3B (0,620)

### Por consistency_jaccard_mean

1. Qwen2.5-7B (0,975) → 2. Phi (0,857) → 3. Qwen2.5-3B (0,818) → 4. Gemma (0,784)

### Por latency_ms_p50 (menor = melhor)

1. Qwen2.5-3B (118 ms) → 2. Gemma (169 ms) → 3. Qwen2.5-7B (224 ms) → 4. Phi (767 ms)

---

## 4. Comparação Fase 1 → Fase 2 (mesmos modelos)

Amostras e protocolos diferem (120×5, T=0.2 vs. 50×10, T=0.7); a tabela é **indicativa**, não um paired test.

| Modelo | macro_f1 (F1) | macro_f1 (F2) | accuracy (F1) | accuracy (F2) |
|--------|---------------|---------------|---------------|---------------|
| Qwen2.5-7B | 0,588 | **0,784** | 0,717 | **0,840** |
| Gemma-2-2B | 0,506 | 0,543 | 0,667 | 0,660 |
| Phi-3.5-mini | 0,481 | 0,574 | 0,625 | 0,680 |
| Qwen2.5-3B | 0,443 | 0,556 | 0,558 | 0,620 |

Todos os finalistas melhoraram macro-F1 na Fase 2, com ganho mais expressivo no Qwen2.5-7B. Gemma manteve accuracy estável, mas com maior abstenção sob T=0,7.

---

## 5. Análise por classe (matriz de confusão)

Artefato: `runs/phase2_deep_dive/<run_id>/by_model/<model_id>/confusion_matrix.csv`  
Recall por classe = diagonal / suporte da classe.

### Qwen2.5-7B-Instruct (melhor modelo)

- Recall médio por classe: **0,803**
- **Recall perfeito (1,0):** Dermatologia, Endocrinologia, Estomaterapia, Gastroenterologia, Mastologia, Nefrologia, Neurologia Pediátrica, Oftalmologia, Ortopedia e Traumatologia, Pneumologia, Psiquiatria, Reumatologia Adulto, Reumatologia Pediátrica
- **Recall zero:** Medicina de Família e Comunidade (confundida com Pneumologia), Neurocirurgia (confundida com Neurologia Adulto)
- **Principais erros parciais:** Cardiologia (50%; confusão com Cirurgia Geral), Cirurgia Geral (75%), Neurologia Adulto e Pediatria (50%)

### Gemma-2-2B-IT

- Recall médio: **0,605**
- **Recall zero:** Cardiologia (6 casos → Cirurgia Geral), Estomaterapia, Medicina de Família, Neurocirurgia, Pediatria
- Maior abstenção do grupo (5,4% das inferências)

### Qwen2.5-3B-Instruct

- Recall médio: **0,630**
- **Recall zero:** Estomaterapia, Neurocirurgia
- Erros frequentes em Cardiologia (33%) e Cirurgia Geral (25%)

### Phi-3.5-mini-instruct

- Recall médio: **0,623**
- **Recall zero:** Estomaterapia, Medicina de Família, Nefrologia, Neurocirurgia
- Accuracy e macro-F1 superiores ao Qwen3B, porém com latência muito maior (p50 767 ms vs. 118 ms)

### Padrões transversais de confusão

- **Cardiologia ↔ Cirurgia Geral** — presente em todos os modelos menores
- **Neurocirurgia → Neurologia** (Adulto/Pediátrica/Oftalmologia) — classes raras (n=1) com alta taxa de erro
- **Classes com n=1 na amostra** — recall instável; interpretar com cautela

---

## 6. Principais observações

### Desempenho preditivo

- **Melhor modelo:** Qwen2.5-7B-Instruct — accuracy 84,0%, macro-F1 0,784, weighted-F1 0,826; consenso exato em 47/50 casos mesmo com T=0,7.
- **Pior entre finalistas:** Gemma-2-2B-IT — menor macro-F1 (0,543) e menor consistência (Jaccard 0,784); múltiplas classes com recall zero.

### Equilíbrio desempenho × custo computacional

- **Qwen2.5-3B:** melhor latência (p50 118 ms) e menor VRAM (~3,1 GB) com F1 intermediário (0,556) — candidato a implantação com restrição de recursos.
- **Gemma-2-2B:** latência boa (169 ms) e VRAM ~3,3 GB, mas desempenho clínico inferior aos demais finalistas.
- **Phi-3.5-mini:** 2º em accuracy (68%), porém latência p50 **767 ms** (p95 938 ms) — inviável para fila síncrona sem otimização.

### Conformidade operacional

| Modelo | JSON | Abstenção (T=0,7) | Alucinação | Timeout |
|--------|------|-------------------|------------|---------|
| Qwen2.5-7B | 100% | 0,2% | 0% | 0% |
| Phi | 100% | 4,0% | 0% | 0% |
| Qwen2.5-3B | 100% | 1,2% | 0% | 0% |
| Gemma | 100% | 5,4% | 0% | 0% |

Todos os finalistas mantêm JSON válido em 100% das inferências. Nenhuma alucinação fora do vocabulário.

### Comportamentos notáveis

- **Qwen2.5-7B** sustenta alta consistência (Jaccard 0,975) apesar da temperatura 3,5× maior que na Fase 1.
- **Gemma** concentra abstenção: sobe de 4,0% (F1) para 5,4% (F2) com T=0,7.
- **Phi** apresenta latência bimodal extrema na Fase 2 (média 541 ms, p50 767 ms) — pior que na Fase 1.
- **Inversão Gemma vs. Qwen3B em accuracy** (66% vs. 62%) com Qwen3B ligeiramente à frente em macro-F1 — dispersão de erros entre classes.

### Conclusão para seleção de backbone

| Cenário | Recomendação |
|---------|--------------|
| Máxima qualidade preditiva | **Qwen2.5-7B-Instruct** |
| Edge / VRAM limitada (~3 GB) | **Qwen2.5-3B-Instruct** |
| Modelo ≤2B | **Gemma-2-2B-IT** (com ressalvas de abstenção e recall em Cardiologia) |
| Não recomendado para produção síncrona | **Phi-3.5-mini** (latência) |

---

## 7. Arquivos de referência

### Configuração e protocolo

| Arquivo | Conteúdo |
|---------|----------|
| `teleconsultations/slm_benchmark_specialty_config.json` | `phases.phase2_deep_dive` |
| `docs/PROTOCOLO_BENCHMARK_SLM_ESPECIALIDADE.md` | Protocolo completo |
| [`PHASE1_TRIAGEM_INICIAL.md`](PHASE1_TRIAGEM_INICIAL.md) | Triagem que precedeu esta fase |

### Amostra e vocabulário

| Arquivo | Conteúdo |
|---------|----------|
| `fixed_samples/phase2_deep_dive/sample_50_specialty.csv` | Painel estratificado (50 casos) |
| `fixed_samples/phase2_deep_dive/sample_specialty_distribution.csv` | Distribuição por especialidade |
| `fixed_samples/vocabulario_19_especialidades.json` | Vocabulário fechado |

### Resultados consolidados (este documento)

| Arquivo | Conteúdo |
|---------|----------|
| **`PHASE2_DEEP_DIVE.md`** | Este documento |
| **`phase2_aggregate_all_models.csv`** | Tabela principal em CSV (4 modelos) |

### Resultados por modelo

Base: `runs/phase2_deep_dive/<run_id>/`

| Modelo | Run ID | Artefatos principais |
|--------|--------|----------------------|
| Qwen2.5-7B | `20260529_131918` | `aggregate_summary.csv`, `benchmark_meta.json`, `RESUMO_BENCHMARK.md`, `tabela_resumo_benchmark.tex` |
| Gemma-2-2B | `20260529_132301` | idem |
| Qwen2.5-3B | `20260529_132607` | idem |
| Phi-3.5-mini | `20260529_141248` | idem |

### Detalhe por inferência e matriz de confusão

| Arquivo | Conteúdo |
|---------|----------|
| `…/by_model/<model_id>/runs_detailed.csv` | 500 inferências por modelo |
| `…/by_model/<model_id>/consistency_by_case.csv` | Consistência por caso |
| `…/by_model/<model_id>/confusion_matrix.csv` | Matriz 19×19 (predição = moda) |

### Script de regeneração

```powershell
python scripts/export_slm_benchmark_summary.py --phase phase2_deep_dive
# ou ambas as fases:
python scripts/export_slm_benchmark_summary.py --phase all
```

---

## 8. Tabela LaTeX (opcional)

```latex
\begin{table}[htbp]
  \centering
  \caption{Aprofundamento (Fase 2): quatro finalistas na classificação de especialidade ($n=50$, 10 runs/caso, $T=0.7$).}
  \label{tab:slm-phase2-deep-dive}
  \small
  \begin{tabular}{lrrrrr}
    \toprule
    Modelo & Acc. & Macro-F1 & Val. esp. & Jaccard & Lat. p50 (ms) \\
    \midrule
    Qwen2.5-7B-Instruct   & 0,840 & 0,784 & 0,998 & 0,975 & 224 \\
    Phi-3.5-mini-instruct & 0,680 & 0,574 & 0,960 & 0,857 & 767 \\
    Qwen2.5-3B-Instruct   & 0,620 & 0,556 & 0,988 & 0,818 & 118 \\
    Gemma-2-2B-IT         & 0,660 & 0,543 & 0,946 & 0,784 & 169 \\
    \bottomrule
  \end{tabular}
\end{table}
```
