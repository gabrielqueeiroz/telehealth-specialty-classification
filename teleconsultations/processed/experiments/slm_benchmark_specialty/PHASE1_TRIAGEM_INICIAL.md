# Fase 1 — Triagem inicial do benchmark SLM (classificação de especialidade)

Documento consolidado para a subseção **Triagem inicial** do capítulo de Resultados e Discussão.

**Gerado a partir dos artefatos em:** `teleconsultations/processed/experiments/slm_benchmark_specialty/`  
**Data dos runs de produção:** 2026-05-29 (UTC ~12:17–12:41)  
**CSV consolidado (6 modelos):** [`phase1_aggregate_all_models.csv`](phase1_aggregate_all_models.csv)

---

## 1. Configuração experimental

### Tarefa e saída

| Item | Valor |
|------|-------|
| Tarefa | Classificação de especialidade médica a partir de `primary_text` |
| Saída esperada | JSON `{"specialty": "<especialidade>"}` ou abstenção `{"specialty": ""}` |
| Prompt | `specialty_chat_json_v3` — conteúdo único (system + user); envelope via chat template GGUF (`/v1/chat/completions`) |
| Implementação | `teleconsultations/slm_benchmark_specialty_prompt.py` |

### Coorte e amostra

| Item | Valor |
|------|-------|
| Coorte | **v2-stable**: registro ≥ 2025-01-01, `status=completed`, `min_label_count=5`, neurologia repartida |
| Casos elegíveis na coorte | 1.587 |
| Amostra Fase 1 | **120 casos** estratificados por `specialty_label` (`random_state=42`) |
| Arquivo da amostra | `fixed_samples/phase1_screening/sample_120_specialty.csv` |
| Classes | **19 especialidades** — `fixed_samples/vocabulario_19_especialidades.json` |

**Vocabulário (19 classes):** Cardiologia, Cirurgia Geral, Dermatologia, Endocrinologia, Estomaterapia, Gastroenterologia, Mastologia, Medicina de Família e Comunidade, Nefrologia, Neurocirurgia, Neurologia Adulto, Neurologia Pediátrica, Oftalmologia, Ortopedia e Traumatologia, Pediatria, Pneumologia, Psiquiatria, Reumatologia Adulto, Reumatologia Pediátrica.

### Protocolo de inferência (Fase 1 / screening)

| Parâmetro | Valor |
|-----------|-------|
| Fase | `phase1_screening` |
| Casos | 120 |
| Runs por caso | 5 |
| **Total de inferências por modelo** | **600** (120 × 5) |
| Temperatura | 0.2 |
| top_p | 0.95 |
| top_k | 40 |
| n_predict | 64 |
| force_json_object | true |
| request_timeout_s | 120 |
| Backend | llama.cpp (`llama_cpp_chat`) |
| Quantização | Q4_K_M (todos os modelos) |
| Predição para métricas supervisionadas | **Moda** das 5 runs por caso |

### Hardware de referência

| Componente | Especificação |
|------------|---------------|
| CPU | AMD Ryzen 7 5800H |
| GPU | NVIDIA RTX 3060 6 GB |
| RAM | 16 GB |

### Modelos avaliados (Fase 1)

| model_id | Nome | GGUF | Run ID |
|----------|------|------|--------|
| `qwen2.5_7b_q4` | Qwen2.5-7B-Instruct | `Qwen2.5-7B-Instruct-Q4_K_M.gguf` | `20260529_123812` |
| `gemma2_2b_q4` | Gemma-2-2B-IT | `gemma-2-2b-it-Q4_K_M.gguf` | `20260529_123430` |
| `phi3.5_mini_q4` | Phi-3.5-mini-instruct | `Phi-3.5-mini-instruct-Q4_K_M.gguf` | `20260529_122449` |
| `qwen2.5_3b_q4` | Qwen2.5-3B-Instruct | `Qwen2.5-3B-Instruct-Q4_K_M.gguf` | `20260529_122140` |
| `llama3.2_3b_q4` | Llama-3.2-3B-Instruct | `Llama-3.2-3B-Instruct-Q4_K_M.gguf` | `20260529_123118` |
| `tinyllama_1.1b_q4` | TinyLlama-1.1B Chat | `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` | `20260529_121715` |

---

## 2. Tabela principal da Fase 1

Métricas extraídas de `aggregate_summary.csv` (último run de produção por modelo).

| model_id | model_name | accuracy | macro_f1 | weighted_f1 | valid_json_rate | parse_success_rate | valid_specialty_rate | abstention_rate | hallucination_rate | semantic_coverage_rate | consistency_jaccard_mean | exact_consensus_rate_mean | exact_consensus_count | failure_timeout_rate | latency_ms_mean | latency_ms_p50 | latency_ms_p95 | ram_mb_peak_mean | vram_mb_peak_mean | vram_mb_peak_max |
|----------|------------|----------|----------|-------------|-----------------|--------------------|-----------------------|-----------------|--------------------|------------------------|--------------------------|---------------------------|----------------------|----------------------|-----------------|----------------|----------------|------------------|-------------------|------------------|
| qwen2.5_7b_q4 | Qwen2.5-7B-Instruct | 0,717 | 0,588 | 0,718 | 1,000 | 1,000 | 1,000 | 0,000 | 0,000 | 1,000 | 0,985 | 0,967 | 116 | 0,000 | 239 | 214 | 394 | 172 | 5.618 | 5.618 |
| gemma2_2b_q4 | Gemma-2-2B-IT | 0,667 | 0,506 | 0,676 | 1,000 | 1,000 | 0,960 | 0,040 | 0,000 | 0,960 | 0,919 | 0,842 | 101 | 0,000 | 190 | 178 | 327 | 174 | 3.463 | 3.468 |
| phi3.5_mini_q4 | Phi-3.5-mini-instruct | 0,625 | 0,481 | 0,610 | 1,000 | 1,000 | 0,998 | 0,002 | 0,000 | 0,998 | 0,964 | 0,933 | 112 | 0,000 | 465 | 217 | 912 | 173 | 4.758 | 4.764 |
| qwen2.5_3b_q4 | Qwen2.5-3B-Instruct | 0,558 | 0,443 | 0,582 | 1,000 | 1,000 | 0,985 | 0,015 | 0,000 | 0,985 | 0,944 | 0,883 | 106 | 0,000 | 139 | 123 | 233 | 173 | 3.208 | 3.208 |
| llama3.2_3b_q4 | Llama-3.2-3B-Instruct | 0,525 | 0,352 | 0,538 | 1,000 | 1,000 | 0,983 | 0,017 | 0,000 | 0,983 | 0,916 | 0,842 | 101 | 0,000 | 143 | 124 | 266 | 175 | 3.540 | 3.540 |
| tinyllama_1.1b_q4 | TinyLlama-1.1B Chat | 0,000 | 0,000 | 0,000 | 0,107 | 0,107 | 0,028 | 0,078 | 0,000 | 0,028 | 0,838 | 0,683 | 82 | 0,000 | 265 | 257 | 325 | 176 | 1.883 | 2.150 |

### Definições das métricas

| Métrica | Definição |
|---------|-----------|
| `valid_json_rate` | Proporção de respostas com JSON parseável |
| `parse_success_rate` | Proporção com campo `specialty` extraído com sucesso |
| `valid_specialty_rate` | Especialidade no vocabulário fechado ou abstenção explícita |
| `abstention_rate` | `{"specialty": ""}` |
| `hallucination_rate` | Especialidade fora do vocabulário (não conta abstenção) |
| `semantic_coverage_rate` | Igual a `valid_specialty_rate` neste benchmark |
| `consistency_jaccard_mean` | Média do Jaccard entre pares de runs no mesmo caso |
| `exact_consensus_rate_mean` | Fração de casos em que as 5 runs coincidem |
| `exact_consensus_count` | Número absoluto de casos com consenso exato (de 120) |
| `accuracy` / `macro_f1` / `weighted_f1` | Sobre predição = moda das 5 runs vs. rótulo humano |

---

## 3. Ranking dos modelos

### Por macro-F1 (critério principal de desempenho multiclasse)

| Posição | Modelo | macro_f1 |
|---------|--------|----------|
| 1 | Qwen2.5-7B-Instruct | 0,588 |
| 2 | Gemma-2-2B-IT | 0,506 |
| 3 | Phi-3.5-mini-instruct | 0,481 |
| 4 | Qwen2.5-3B-Instruct | 0,443 |
| 5 | Llama-3.2-3B-Instruct | 0,352 |
| 6 | TinyLlama-1.1B Chat | 0,000 |

### Por accuracy

1. Qwen2.5-7B (0,717) → 2. Gemma (0,667) → 3. Phi (0,625) → 4. Qwen2.5-3B (0,558) → 5. Llama (0,525) → 6. TinyLlama (0,000)

### Por consistency_jaccard_mean

1. Qwen2.5-7B (0,985) → 2. Phi (0,964) → 3. Qwen2.5-3B (0,944) → 4. Gemma (0,919) → 5. Llama (0,916) → 6. TinyLlama (0,838)

### Por latency_ms_p50 (menor = melhor)

1. Qwen2.5-3B (123 ms) → 2. Llama-3.2-3B (124 ms) → 3. Gemma (178 ms) → 4. Qwen2.5-7B (214 ms) → 5. Phi (217 ms) → 6. TinyLlama (257 ms)

---

## 4. Principais observações

### Desempenho preditivo

- **Melhor modelo:** Qwen2.5-7B-Instruct — maior accuracy (71,7%), macro-F1 (58,8%), weighted-F1 (71,8%) e consistência (Jaccard 0,985; consenso exato em 116/120 casos).
- **Pior modelo:** TinyLlama-1.1B Chat — accuracy e F1 zerados; inviável para a tarefa nesta configuração.

### Equilíbrio desempenho × estabilidade × custo

- **Gemma-2-2B-IT:** 2º em accuracy/F1; JSON perfeito; VRAM ~3,5 GB; trade-off de 4% de abstenção.
- **Phi-3.5-mini-instruct:** 3º em F1; cobertura semântica 99,8%; alta consistência; latência média elevada (465 ms) com cauda longa (p95 912 ms).
- **Qwen2.5-3B-Instruct:** menor latência p50 (123 ms); VRAM ~3,2 GB; F1 intermediário com boa aderência ao vocabulário.

### Conformidade operacional (JSON e vocabulário)

| Modelo | Observação |
|--------|------------|
| **TinyLlama** | Falha massiva de JSON (10,7% válido); ecoa o prompt em vez de produzir `{"specialty": "..."}` |
| **Gemma** | Maior abstenção (4,0%) entre os modelos viáveis |
| **Phi, Qwen3B, Llama, Qwen7B** | JSON estável (100%); abstenção ≤ 1,7% |
| **Todos** | `hallucination_rate = 0` e `failure_timeout_rate = 0` |

### Comportamentos inesperados

- **Phi:** p50 competitivo (217 ms), mas média 465 ms e p95 912 ms — distribuição bimodal de latência.
- **TinyLlama:** Jaccard relativamente alto (0,84) apesar de predição clínica inútil (repetição sistemática do prompt).

### Seleção para Fase 2

**Avançaram para `phase2_deep_dive`:** Qwen2.5-7B, Gemma-2-2B, Phi-3.5-mini, Qwen2.5-3B.

**Excluídos:** Llama-3.2-3B (pior F1 entre os 3B) e TinyLlama (falha estrutural de saída).

---

## 5. Critério de seleção para a Fase 2

Configuração em `teleconsultations/slm_benchmark_specialty_config.json` → `phases.phase2_deep_dive.model_ids`.

| Modelo | Justificativa |
|--------|---------------|
| **Qwen2.5-7B-Instruct** | Teto de desempenho na triagem; referência de qualidade preditiva e consistência; custo de VRAM (~5,6 GB) aceitável no hardware alvo. |
| **Gemma-2-2B-IT** | Melhor modelo ≤2B; 2º lugar em accuracy/F1; adequado à RTX 3060 6 GB; candidato para cenários com restrição de memória. |
| **Phi-3.5-mini-instruct** | 3º em F1 com cobertura semântica quase perfeita; família distinta (Microsoft) para diversidade de backbone na Fase 2. |
| **Qwen2.5-3B-Instruct** | Melhor compromisso latência × VRAM; p50 mais baixo; mesma família do líder 7B, útil para ablação de escala. |

**Não selecionados:**

| Modelo | Motivo |
|--------|--------|
| **Llama-3.2-3B-Instruct** | Menor macro-F1 (0,352) entre instruct de 3B; sem vantagem de latência ou VRAM sobre Qwen3B. |
| **TinyLlama-1.1B Chat** | ~89% de falha de parse JSON; incapaz de cumprir o contrato de saída estruturada. |

> **Nota:** o protocolo original (`PROTOCOLO_BENCHMARK_SLM_ESPECIALIDADE.md`) menciona “dois finalistas”, mas a configuração e os runs de Fase 2 incluem **quatro** modelos.

---

## 6. Arquivos de referência

### Configuração e protocolo

| Arquivo | Conteúdo |
|---------|----------|
| `teleconsultations/slm_benchmark_specialty_config.json` | Parâmetros de fases, modelos, inferência |
| `docs/PROTOCOLO_BENCHMARK_SLM_ESPECIALIDADE.md` | Protocolo completo |
| `teleconsultations/processed/experiments/slm_benchmark_specialty/README.md` | Estrutura de diretórios e comandos |

### Amostra e vocabulário

| Arquivo | Conteúdo |
|---------|----------|
| `fixed_samples/phase1_screening/sample_120_specialty.csv` | Painel estratificado (120 casos) |
| `fixed_samples/phase1_screening/sample_specialty_distribution.csv` | Distribuição por especialidade |
| `fixed_samples/vocabulario_19_especialidades.json` | Vocabulário fechado |

### Resultados consolidados (este documento)

| Arquivo | Conteúdo |
|---------|----------|
| **`PHASE1_TRIAGEM_INICIAL.md`** | Este documento |
| **`phase1_aggregate_all_models.csv`** | Tabela principal em CSV (6 modelos) |

### Resultados por modelo (runs individuais)

Base: `runs/phase1_screening/<run_id>/`

| Modelo | Run ID | Artefatos principais |
|--------|--------|----------------------|
| TinyLlama | `20260529_121715` | `aggregate_summary.csv`, `benchmark_meta.json`, `RESUMO_BENCHMARK.md`, `tabela_resumo_benchmark.tex` |
| Qwen2.5-3B | `20260529_122140` | idem |
| Phi-3.5-mini | `20260529_122449` | idem |
| Llama-3.2-3B | `20260529_123118` | idem |
| Gemma-2-2B | `20260529_123430` | idem |
| Qwen2.5-7B | `20260529_123812` | idem |

### Detalhe por inferência (auditoria / exemplos)

| Arquivo | Conteúdo |
|---------|----------|
| `runs/phase1_screening/<run_id>/by_model/<model_id>/runs_detailed.csv` | Uma linha por inferência (600/modelo) |
| `runs/phase1_screening/<run_id>/by_model/<model_id>/consistency_by_case.csv` | Consistência agregada por caso |

### Script de regeneração

```powershell
python scripts/export_slm_benchmark_summary.py
```

Regenera `phase1_aggregate_all_models.csv` e `phase2_aggregate_all_models.csv` a partir dos runs em `runs/`.

---

## 7. Tabela LaTeX (opcional)

Disponível por modelo em `runs/phase1_screening/<run_id>/tabela_resumo_benchmark.tex`.

Exemplo consolidado (accuracy, macro-F1, valid_specialty, Jaccard, p50):

```latex
\begin{table}[htbp]
  \centering
  \caption{Triagem inicial (Fase 1): seis SLMs na classificação de especialidade ($n=120$, 5 runs/caso, $T=0.2$).}
  \label{tab:slm-phase1-screening}
  \small
  \begin{tabular}{lrrrrr}
    \toprule
    Modelo & Acc. & Macro-F1 & Val. esp. & Jaccard & Lat. p50 (ms) \\
    \midrule
    Qwen2.5-7B-Instruct  & 0,717 & 0,588 & 1,000 & 0,985 & 214 \\
    Gemma-2-2B-IT        & 0,667 & 0,506 & 0,960 & 0,919 & 178 \\
    Phi-3.5-mini-instruct& 0,625 & 0,481 & 0,998 & 0,964 & 217 \\
    Qwen2.5-3B-Instruct  & 0,558 & 0,443 & 0,985 & 0,944 & 123 \\
    Llama-3.2-3B-Instruct& 0,525 & 0,352 & 0,983 & 0,916 & 124 \\
    TinyLlama-1.1B Chat  & 0,000 & 0,000 & 0,028 & 0,838 & 257 \\
    \bottomrule
  \end{tabular}
\end{table}
```
