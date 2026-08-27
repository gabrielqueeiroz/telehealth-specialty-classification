# Pipeline - Passo a Passo

## 1) O que existe hoje no projeto
Hoje temos dois blocos principais:

1. **Pipeline de classificacao supervisionada (v1 baseline)**
   - Script principal: `teleconsultations/run_shadow_mode_experiment.py`
   - Modelo atual: RandomForest (nao SLM)
   - Features: **TF-IDF do texto** + **features CIAP (code_dict)**

2. **Plano de evolucao com SLM + LoRA (v2)**
   - Ja documentado em `docs/PROTOCOLO_V2_LITE.md` e `docs/CONFIG_LORA_V2_LITE.md`
   - Nao substitui automaticamente o v1; compara resultados.

## 2) Onde o TF-IDF entra exatamente
No `run_shadow_mode_experiment.py`:
- o texto clinico (`primary_text`) passa por `TfidfVectorizer`:
  - `ngram_range=(1,2)`
  - `max_features` (padrao no script: 20000)
  - `min_df=2`
  - `sublinear_tf=True`
- o vetor TF-IDF e concatenado com as features CIAP (`code_dict`) para formar a matriz de entrada.

Resumo:
- TF-IDF transforma texto em vetor numerico esparso;
- esse vetor, junto com CIAP, alimenta o classificador.

## 3) Fluxo completo do baseline v1 (shadow mode)
1. Carrega dados internos (`load_internal`) e monta tabela (`build_classification_table`).
2. Faz split temporal ou aleatorio (`_compute_split_indices`).
3. Extrai features:
   - texto -> TF-IDF (se `--use-text`);
   - ontologia -> `code_dict` em vetor.
4. Treina RandomForest.
5. Prediz classes + probabilidades.
6. Aplica regra de threshold/fallback (`Sem sugestao`).
7. Calcula metricas.
8. Salva artefatos em `teleconsultations/processed/experiments/...`.

## 4) Output gerado hoje (v1)
Arquivos principais:
- `shadow_mode_metrics.json`
- `shadow_mode_predictions.csv`
- `shadow_mode_explanations.csv` (se `--explain`)
- `shadow_mode_threshold_grid.csv` (se `--threshold-grid`)
- `shadow_mode_cv_folds.csv` + `shadow_mode_cv_summary.json` (se CV ativa)

Campos relevantes em `shadow_mode_metrics.json`:
- qualidade: `accuracy`, `macro_f1`, `weighted_f1`, `top3_accuracy`, `cohen_kappa`, `brier_score`
- seguranca: `critical_recall_macro`, `fallback_rate`
- operacao: `latency_p50_ms`, `latency_p95_ms`
- rastreio: `validation_mode`, `threshold`, `low_confidence_threshold`, `top_k`

## 5) Relacao com LoRA
Importante:
- LoRA **nao** e aplicado diretamente no RandomForest + TF-IDF.
- LoRA e uma tecnica para ajustar modelos de linguagem (SLM/LLM).
- Portanto, no v2 fazemos comparacao:
  - baseline v1 congelado (TF-IDF + CIAP + RF)
  - fluxo SLM base
  - fluxo SLM + LoRA

## 6) Arquivos para consulta rapida
- `teleconsultations/run_shadow_mode_experiment.py` (implementacao baseline)
- `teleconsultations/SHADOW_MODE_ARCHITECTURE.md` (visao arquitetural)
- `docs/EXPERIMENTOS.md` (protocolo geral)
- `docs/CONFIG_LORA_V2_LITE.md` (configuracao de LoRA)

## 7) Diagrama (pipeline atual vs evolucao SLM+LoRA)
```text
PIPELINE ATUAL (v1 baseline)

Texto clinico bruto ---------------------> normalize_clinical_text -------------------+
                                                                                    |
                                                                                    v
                                                                         TF-IDF (vetor esparso)
                                                                                    |
Codigos no texto (CIAP/CID) -> extract_text_codes -> code_dict -> vetor CIAP ------+
                                                                                    |
                                                                                    v
                                                                  concat [TF-IDF + CIAP]
                                                                                    |
                                                                                    v
                                                                       RandomForestClassifier
                                                                                    |
                                                                                    v
                                         probabilidades -> threshold/fallback -> outputs
                                                              (metrics + predictions)


EVOLUCAO PLANEJADA (v2 SLM + LoRA)

Texto clinico bruto -> SLM base / SLM+LoRA -> saida estruturada -> avaliacao comparativa
                                           (base vs lora)            vs baseline v1
```
