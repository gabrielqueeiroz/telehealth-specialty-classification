# Tabelas comparativas de resultados

## 0) Periodo temporal por experimento (fonte: `registration_datetime`)

Os numeros abaixo referem-se ao **intervalo minimo/maximo observado no CSV de entrada** (UTC), antes ou independentemente do filtro de elegibilidade do classificador. O `n_samples` nas tabelas 1--3 e o split temporal usam apenas linhas que passam em `build_classification_table` (ex.: `completed`, `target_mode=single`, `min_label_count`, etc.).

| Experimento / bloco | Arquivo de entrada (no codigo) | Janela bruta no CSV (UTC) | Observacao |
|---|---|---|---|
| Cenarios **A1--A9** (secoes 1 e 2) | `teleconsultations/internal/teleconsultations_internal.csv` via `load_internal()` em `run_modular_scenarios.py` | **2025-01-03** a **2026-04-29** | `n_samples=1580` na rodada versionada = casos elegiveis apos filtros. |
| **v2_stable_from_2025_01** (secao 3) | Mesmo export interno padrao (`teleconsultations_internal.csv`) conforme rodada | **2025-01-03** a **2026-04-29** | `n_samples=1585` no shadow (ligeiramente diferente do modular por filtros/protocolo do runner). |
| **v2_full_refresh** (`v2_full`, secao 3) | `teleconsultations/internal/teleconsultations_internal_v2.csv` | **2024-06-21** a **2026-04-29** | Inclui periodo anterior a 2025-01 (“ruido” de adocao inicial). Shadow: `n_samples=1812`, `n_classes=20` (espaco de rotulos pode diferir do recorte >= 2025-01). Artefatos: `teleconsultations/processed/experiments/v2_full_refresh/`. |
| **v1_stable_2025_01_to_2026_03_03** | `teleconsultations/internal/teleconsultations_internal_v1_stable_2025_01_to_2026_03_03.csv` | **2025-01-03** a **2026-03-03** | Recorte explicito `>= 2025-01-01` e `<= 2026-03-03` (fim do dia UTC); compara com `v2` mantendo ~2 meses a mais no `v2`. |
| **v1_baseline_congelado** (referencia historica, fora da tabela 3) | Entrada padrao + `--critical-classes`, ver `experiment_registry.json` | Snapshot da rodada congelada | Mantido em `teleconsultations/processed/experiments/v1_baseline_congelado/` para governanca; **nao** comparar diretamente com as tres linhas atuais da secao 3 (protocolo diferente). |

**Split temporal (secoes 2 e 3, e shadow):** ordenacao por `registration_datetime`; aproximadamente **80%** das linhas elegiveis no passado para treino e **20%** no periodo mais recente para teste (`test_size=0.2`), sem alterar o recorte de datas do arquivo de entrada.

---

## 0b) Cenarios com e sem ontologia: o que significa e se entra no texto

No **runner modular** (`teleconsultations/run_modular_scenarios.py`):

- **Texto do input do modelo:** TF-IDF sempre sobre a coluna **`primary_text`** quando o cenario usa texto (`use_text=True`).
- **Com ontologia (ex.: A3, A5, A6):** o modelo recebe **em paralelo** um bloco de features **CIAP-2** obtido por `DictVectorizer` sobre o campo estruturado **`code_dict`** (presenca/intensidade dos codigos por caso). Isso **nao** concatena rotulos ou descricoes da ontologia dentro da string de `primary_text`; sao **colunas esparsas adicionais** ao vetor de texto.
- **Sem ontologia:** **A1** = apenas TF-IDF de `primary_text`. **A9** = texto + **contexto tabular** (ex.: ano/mes/dia do pedido, tipo de teleconsulta, unidade), **sem** o bloco CIAP de `code_dict`.

No **shadow mode** (`teleconsultations/run_shadow_mode_experiment.py` com `--use-text`), a logica e a mesma ideia: TF-IDF em `primary_text` **mais** matriz CIAP derivada de `code_dict` (nao e prompt com texto da ontologia embutido).

---

## 0c) Runner modular Ax: modelo, fallback e metricas

- **Modelo nos cenarios A1--A9:** `RandomForestClassifier` + TF-IDF (`sklearn`), **nao** SLM nem LoRA. Experimentos com Qwen/LoRA usam outros scripts (ex.: `run_lora_embedding_rf_experiment.py`) e compoem outro eixo de resultados.
- **Fallback no A6:** apenas o cenario **A6** chama `suggest_labels_with_threshold` para contar `fallback_rate`. As metricas **accuracy / macro-F1 / weighted-F1** da tabela modular vêm de `clf.predict` (top-1 do RF), **iguais entre A5 e A6** na mesma rodada; por isso A1/A3/A5/A9 aparecem com `fallback_rate=0` **por definicao do experimento**, nao porque a politica de confianca esteja ativa.
- **Shadow mode:** com `--use-text`, accuracy/F1 tambem sao calculadas sobre o **top-1 do RF**; `fallback_rate` mede quantas vezes a politica de limiar devolveria `Sem sugestao` (ver codigo em `run_shadow_mode_experiment.py`).

---

## 1) Cenarios Ax (runner modular) - Random holdout

| Cenario | Accuracy | Macro-F1 | Weighted-F1 | Fallback rate |
|---|---:|---:|---:|---:|
| A1 | 0.756 | 0.555 | 0.723 | 0.000 |
| A3 | 0.766 | 0.568 | 0.732 | 0.000 |
| A5 | 0.782 | 0.578 | 0.744 | 0.000 |
| A6 | 0.782 | 0.578 | 0.744 | 0.123 |
| A9 | 0.782 | 0.590 | 0.750 | 0.000 |

## 2) Cenarios Ax (runner modular) - Temporal holdout

| Cenario | Accuracy | Macro-F1 | Weighted-F1 | Fallback rate |
|---|---:|---:|---:|---:|
| A1 | 0.731 | 0.510 | 0.707 | 0.000 |
| A3 | 0.731 | 0.502 | 0.708 | 0.000 |
| A5 | 0.725 | 0.486 | 0.705 | 0.000 |
| A6 | 0.725 | 0.486 | 0.705 | 0.184 |
| A9 | 0.722 | 0.495 | 0.704 | 0.000 |

## 3) Shadow mode (v1 recortado, v2 stable e v2 full com ruido temporal)

Mesmo protocolo de sombra quando nao indicado o contrario: `temporal_holdout`, `text+ciap` (`--use-text`), **sem** `--critical-classes`, thresholds padrao do runner (`threshold=0.35`, `low_confidence_threshold=0.25`, `top_k=3`, `min_label_count=5`).

| Experimento | n_samples | n_classes | Accuracy | Top-3 Acc | Macro-F1 | Weighted-F1 | Fallback rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1_stable_2025_01_to_2026_03_03 | 1521 | 19 | 0.711 | 0.855 | 0.455 | 0.687 | 0.375 |
| v2_stable_from_2025_01 | 1585 | 19 | 0.735 | 0.868 | 0.482 | 0.716 | 0.356 |
| v2_full_refresh | 1812 | 20 | 0.738 | 0.870 | 0.467 | 0.713 | 0.359 |

Observacao: **v2_full_refresh** treina/avalia sobre `teleconsultations_internal_v2.csv` (janela minima **2024-06-21** UTC ate **2026-04-29** UTC no snapshot atual), expondo o periodo pre-2025 com maior ruido de adocao. **v2_stable** e **v1** recortado compartilham a faixa a partir de 2025-01 no `v2`, mas diferem no teto temporal (`v1` ate 2026-03-03; `v2_stable` ate 2026-04-29).

**Comparabilidade:** `n_classes` **20** no full vs **19** nos recortes indica mudanca no conjunto de rotulos apos `min_label_count`; interpretar comparativos de F1 como **indicativos**, nao como equivalencia estrita de espaco de classes.

**Referencia historica (fora desta triade):** `v1_baseline_congelado` permanece versionado com `--critical-classes "Cardiologia,Neurologia"`; ver `teleconsultations/processed/experiments/experiment_registry.json` e pasta `v1_baseline_congelado/`.

**v1_stable_2025_01_to_2026_03_03 (rodada 2026-05-04):** mesmo protocolo que `v2_stable` (`temporal_holdout`, `text+ciap`, **sem** `--critical-classes`), mas com janela temporal fechada em **2026-03-03**. Artefatos em `teleconsultations/processed/experiments/v1_stable_2025_01_to_2026_03_03/` e CSV em `teleconsultations/internal/teleconsultations_internal_v1_stable_2025_01_to_2026_03_03.csv`, gerado por `scripts/build_v1_stable_2025_01.py --start 2025-01-01 --end 2026-03-03`.

**Comparabilidade temporal declarada:** `v1` ficou em `2025-01-03` ate `2026-03-03`, enquanto `v2_stable` vai ate `2026-04-29` (aprox. 2 meses extras no `v2`). Assim, a diferenca de desempenho passa a refletir tambem o efeito de cauda temporal mais recente no `v2`.

## 4) Tabela operacional (inclui A0 baseline humano)

Esta tabela complementa as metricas de classificacao com indicadores operacionais para banca.  
`A0` entra aqui por ser baseline humano/assistencial (nao um cenario do runner modular).

| Cenario | Tipo | Acuracia em temporal holdout (%) | Cobertura sem fallback (%) | Observacoes |
|---|---|---:|---:|---|
| A0 | Baseline humano (legado) | N/D | N/D | Referencia operacional pre-IA (fora do runner Ax) |
| A1 | IA texto puro | 73.1 | 100.0 | Sem ontologia e sem fallback |
| A3 | IA texto + ontologia | 73.1 | 100.0 | Ganho de consistencia clinica esperado |
| A5 | IA completo (sem fallback) | 72.5 | 100.0 | Pipeline completo sem regra de seguranca |
| A6 | IA completo + fallback | 72.5 | 81.6 | Cobertura estimada em temporal holdout (1 - 0.184) |
| A9 | IA sem ontologia | 72.2 | 100.0 | Mede contribuicao da camada ontologica |

Notas desta tabela:
- `Acuracia em temporal holdout` = desempenho tecnico em classificacao no split temporal (nao mede diretamente desfecho assistencial em producao).
- `N/D` indica dado operacional nao observado diretamente nos artefatos versionados atuais.

## 5) Nota de comparabilidade (recomendada para texto da banca)

- `A1/A3/A5/A6/A9` sao comparaveis entre si no runner modular (mesmo protocolo).
- `A0` nao foi descartado; ele e baseline operacional e deve aparecer em tabela propria.
- Para conclusoes robustas, manter separado:
  - bloco tecnico (accuracy/F1/fallback),
  - bloco operacional (tempo, aderencia, cobertura assistencial).
- Importante: os cenarios Ax desta tabela operacional refletem o runner modular versionado (n=1580), enquanto a secao 3 compara `v1_stable_2025_01_to_2026_03_03`, `v2_stable_from_2025_01` e `v2_full_refresh` (ver secoes 0 e 0c).

## 6) Definicao de n_samples (evitar ambiguidade)

- `n_samples` nas tabelas de experimento representa o total de casos **elegiveis para modelagem/classificacao** apos filtros do pipeline, e nao o total bruto coletado no snapshot.
- Em geral, a base elegivel aplica criterios como:
  - status concluido (`completed`),
  - alvo em modo single (`target_mode=single`),
  - suporte minimo por classe (`min_label_count=5`),
  - normalizacoes/curadorias de rotulo.
- Portanto, diferencas grandes no bruto podem se traduzir em diferencas menores no `n_samples` final usado nas metricas.

## 7) Criterio documentado para o recorte a partir de janeiro/2025

Em `docs/ANALISE_V1_V2_EDA_E_PARECER.md` o recorte `v2_stable_2025_01` (>= 2025-01) e apresentado como **candidato forte** para:

- reduzir ruido da **fase inicial de adocao** do servico;
- comparar `v2_full` vs `v2_stable` em protocolo fixo (`text+ciap`, `temporal_holdout`, `min_label_count=5`), observando **melhora de macro-F1 / weighted-F1** com metricas globais proximas.

Nao ha no repositorio uma regra automatica tipo "escolher janeiro por teste formal de changepoint"; a escolha e **empirica + justificativa de robustez**, alinhada ao EDA e ao comparativo full vs stable.

## 8) Comparativo executivo (5 pipelines — apresentacao parcial)

Recorte consolidado para slide/banca. **Artefatos LaTeX/Markdown:** `docs/tabela_slide_pipelines_parcial.tex`, `docs/tabela_slide_pipelines_parcial.md`.

| Pipeline | Experimento (artefato) | n_test | Accuracy | Macro-F1 | Weighted-F1 | Top-3 | Fallback rate | Lat. p50 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + RF + CIAP (shadow) | `v2_stable_from_2025_01/shadow_mode_metrics.json` | 317 | 0.7350 | 0.4823 | 0.7162 | **0.8675** | **0.3565** | **53.22** |
| Qwen2.5-3B + LoRA (gerativo) | `v2_latest_slm_lora/v2_lite_qwen25_3b_lora_full_metrics.json` | 316 | **0.8608** | **0.7760** | **0.8451** | n/a | 0.0000 | 1137.04 |
| Qwen2.5-3B sem LoRA (gerativo) | `v2_latest_slm_lora/v2_lite_best_slm_no_lora_metrics.json` | 316 | 0.5190 | 0.4291 | 0.5621 | n/a | 0.1835 | 808.94 |
| Qwen + LoRA → RF (embeddings) | `lora_embedding_rf_full/lora_embedding_rf_metrics.json` | 316 | 0.7152 | 0.3990 | 0.6738 | **0.8861** | 0.0000† | 57.80 |
| Qwen base → RF (embeddings) | `lora_embedding_rf_base_only/lora_embedding_rf_metrics.json` | 316 | 0.6551 | 0.3445 | 0.6113 | 0.8354 | 0.0000† | 63.48 |

**Negrito na tabela** = melhor por coluna (maior Acc./F1/Top-3/Fallback; menor latência). **Critical recall omitido** nesta versão parcial (recálculo pós-apresentação).

**Leitura para apresentacao parcial:** comparar `fallback_rate` de forma direta apenas entre shadow e SLMs gerativos. † Nos híbridos, 0% com `fallback_threshold=0`.

Fonte oficial do cenario "SLM sem LoRA": `teleconsultations/processed/experiments/v2_latest_slm_lora/v2_lite_best_slm_no_lora_metrics.json` (espelha `v2_lite_qwen25_3b_lora_base_no_lora_full_metrics.json`).

## 9) Protocolo utilizado nos experimentos (resumo padronizado)

Para garantir comparabilidade entre os cenarios reportados na secao 8:

- **Base de dados:** `teleconsultations/internal/teleconsultations_internal.csv` (ou recorte versionado equivalente);
- **Filtros de elegibilidade:** `status=completed`, `target_mode=single`, `min_label_count=5`;
- **Split:** `temporal_holdout` com `test_size=0.2` (treino no passado, teste no periodo mais recente);
- **Rotulo alvo:** `specialty_label` (`medicalspecialty_first` no pipeline de construcao da tabela);
- **Baseline sem SLM:** RF com features `TF-IDF(1,2)` + CIAP (`code_dict`);
- **SLM com/sem LoRA:** avaliacao gerativa no mesmo holdout temporal, parse de resposta para classe conhecida;
- **SLM+LoRA + RF:** embeddings do SLM+adapter (mean pooling) e classificador RF sobre vetor latente;
- **Metricas priorizadas para banca:** `accuracy`, `macro_f1`, `weighted_f1`, `critical_recall_macro`, `fallback_rate`, `latency_p50_ms`, `latency_p95_ms` (e `top3_accuracy` quando aplicavel).

## 10) Benchmarking de SLM

### 10.1 Benchmark versionado (arquivo oficial no repositorio)

Fonte: `teleconsultations/processed/experiments/pipeline_benchmark_qwen3b_summary.json`

| Modelo | n_records | valid_json_rate | hallucination_rate | consistency_jaccard_mean | latency_p50 (ms) | latency_p95 (ms) | Escopo |
|---|---:|---:|---:|---:|---:|---:|---|
| `qwen2.5_3b_q4` | 360 | 0.7306 | 0.2472 | 0.8935 | 1950.74 | 2094.32 | `pipeline_slm_extraction` (strict CIAP) |

Configuracao do benchmark acima: `max_cases=120`, `runs_per_case=3`, `strict_ciap_enabled=true`.

### 10.2 Benchmark comparativo historico (curadoria interna para shortlist)

Resumo usado na etapa de qualificacao de modelos (120 casos, 3 repeticoes/caso):

| Modelo | Faixa | JSON valido | Alucinacao | Latencia p50 (ms) |
|---|---|---:|---:|---:|
| `tinyllama_1.1b_q4` | Inferior | 0.3167 | 0.0000 | 761.63 |
| `qwen2.5_3b_q4` | Intermediario | 0.7306 | 0.2472 | 1950.74 |
| `phi3.5_mini_q4` | Intermediario | 0.9083 | 0.3667 | 2253.22 |
| `llama3.2_3b_q4` | Intermediario | 0.1111 | 0.0167 | 1983.97 |
| `qwen2.5_7b_q4_optional` | Superior | 0.9750 | 0.5000 | 606.34 |

Leitura executiva: `qwen2.5_3b_q4` foi escolhido como melhor **trade-off** para evolucao com LoRA no ambiente atual, equilibrando qualidade estrutural, consistencia e custo operacional.
