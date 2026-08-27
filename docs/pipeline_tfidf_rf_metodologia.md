# Pipeline baseline TF-IDF + Random Forest — metodologia

Relatório para a subseção **“Pipeline baseline baseado em TF-IDF e Random Forest”** da dissertação. Valores ausentes no código estão marcados como **não identificado** (padrões sklearn 1.7.1 quando o script não redefine o parâmetro).

**Scripts principais:** `teleconsultations/run_shadow_mode_experiment.py`, `teleconsultations/run_modular_scenarios.py`, `teleconsultations/inference.py`, `teleconsultations/dataset.py`, `teleconsultations/preprocessing/codes.py`.

**Documentação relacionada:** `docs/PIPELINE_PASSO_A_PASSO.md`, `teleconsultations/SHADOW_MODE_ARCHITECTURE.md`, `docs/RESULTADOS_TABELAS_COMPARATIVAS.md`, `docs/FALLBACK_EXCECOES_EXPERIMENTOS.md`, `teleconsultations/QUALIFICATION_SCENARIO_MATRIX.md`.

---

## 1. Entrada do pipeline

### Campo textual

| Item | Valor | Fonte |
|------|-------|--------|
| Texto para TF-IDF | Coluna **`primary_text`** | `build_classification_table`, `run_shadow_mode_experiment.py`, `run_modular_scenarios.py` |
| Construção de `primary_text` | Concatenação + `normalize_clinical_text` de: `doubts`, `casedescription`, `clinicalexam`, `diagnostichypothesis`, `medicalprescription` | `dataset.default_text_columns()`, `dataset.py` |
| Normalização pré-TF-IDF | Maiúsculas, espaços colapsados, travessão → hífen | `preprocessing/codes.py` → `normalize_clinical_text` |

### Features auxiliares (além do TF-IDF)

| Modo | TF-IDF (`primary_text`) | CIAP (`code_dict`) | Contexto tabular |
|------|-------------------------|-------------------|------------------|
| Shadow **sem** `--use-text` (padrão CLI) | não | sim | não |
| Shadow **com** `--use-text` | sim | sim | não |
| Modular **A1** | sim | não | não |
| Modular **A3** | sim | sim (`DictVectorizer`) | não |
| Modular **A5 / A6** | sim | sim | sim (`request_year`, `request_month`, `request_day`, `typeteleconsultation`, `unit_code`, `telehealthunit_cnes`) |
| Modular **A9** | sim | não | sim |

O **`code_dict`** não é anotação externa: códigos CIAP-2 são **extraídos do próprio `primary_text`** por regras (`extract_text_codes` → chaves `ciap_*`, valor 1). Nos experimentos de especialidade: `include_cid10=False` (`dataset.build_classification_table`).

No shadow, `code_dict` vira matriz binária via `pd.DataFrame.from_records(...)`; no modular, `DictVectorizer(sparse=True)`.

### Filtros de coorte / dataset

| Filtro | Valor típico | Fonte |
|--------|--------------|--------|
| Entrada bruta | `load_internal()` → `teleconsultations/internal/teleconsultations_internal.csv` (ou Parquet) | `dataset.load_internal` |
| `status` | `completed` (`status_normalized`) | `build_classification_table` |
| `target_mode` | `single` | runners |
| Rótulo | `medicalspecialty_first` → renomeado **`specialty_label`** | `build_classification_table` |
| `min_label_count` | **5** (default CLI) | `argparse` |
| `primary_text` vazio | linha removida | `build_classification_table` |
| Normalização de especialidade | sim (shadow/modular); modular também `split_unspecified_neurology=True` | `run_modular_scenarios.py` |

Recorte temporal **≥ 2025-01-01** não está no código do RF; depende do CSV passado em `--input` (ver `docs/RESULTADOS_TABELAS_COMPARATIVAS.md`).

### Rótulo-alvo e tipo de tarefa

| Item | Valor | Fonte |
|------|-------|--------|
| Alvo de treino | **`specialty_label`** (uma especialidade por caso) | `LabelEncoder` + `clf.fit` |
| Treino | **single-label** multiclasse | `target_mode="single"` |
| Inferência operacional | **multi-rótulo sugerido** (lista) via limiares + `top_k`; métricas de ranking usam **top-3** (`top_k_accuracy_score`, k=3) | `inference.py`, `run_shadow_mode_experiment.py` |
| Métricas de acurácia/F1 reportadas | **Top-1 do RF** (`clf.predict`), não a lista com fallback | `classification_report(y_test, pred)` |

---

## 2. Pré-processamento textual (antes do TF-IDF)

| Etapa | Implementação | Fonte |
|-------|---------------|--------|
| Normalização clínica | `normalize_clinical_text`: UPPERCASE, trim, colapso de espaços | `codes.py` |
| Remoção de vazios | Linhas com `len(primary_text)==0` excluídas na tabela | `dataset.py` |
| Stopwords customizadas | **não identificado** (não passadas ao vectorizer) | — |
| Tokenização | Padrão sklearn (`analyzer='word'`, token pattern padrão) | `TfidfVectorizer` defaults |
| `lowercase` do vectorizer | Default sklearn **`True`** — atua sobre texto já em maiúsculas (efeito neutro) | sklearn 1.7.1 default |

### Tabela resumida — parâmetros TF-IDF

| Parâmetro | Shadow / CV | Modular (A1–A9) | Definido em código? |
|-----------|-------------|-------------------|---------------------|
| `ngram_range` | **(1, 2)** | **(1, 2)** | sim |
| `max_features` | **20000** (default CLI) | **8000** (default CLI) | sim |
| `min_df` | **2** | **2** | sim |
| `max_df` | 1.0 | 1.0 | não (default sklearn) |
| `sublinear_tf` | **True** | **True** | sim |
| `norm` | `'l2'` | `'l2'` | não (default sklearn) |
| `use_idf` | **True** | **True** | não (default sklearn) |
| `smooth_idf` | **True** | **True** | não (default sklearn) |
| `stop_words` | None | None | não (default sklearn) |
| `dtype` | float64 | float64 | não (default sklearn) |
| `token_pattern` | padrão word | padrão word | não |
| `fit` / `transform` | `fit` só em **treino**; `transform` no teste | idem | sim |

**Vetorização:** matriz esparsa CSR; concatenação com CIAP via `scipy.sparse.hstack(..., format='csr')` quando há texto + códigos.

---

## 3. Random Forest

| Parâmetro | Valor | Fonte |
|-----------|-------|--------|
| Classe | `sklearn.ensemble.RandomForestClassifier` | `run_shadow_mode_experiment.py`, `run_modular_scenarios.py` |
| `n_estimators` | **300** | sim |
| `random_state` | **42** | sim |
| `n_jobs` | **-1** | sim |
| `class_weight` | **`"balanced_subsample"`** | sim |
| `max_depth` | None | não (default sklearn) |
| `min_samples_split` | 2 | não (default sklearn) |
| `min_samples_leaf` | 1 | não (default sklearn) |
| `max_features` | `'sqrt'` (classificação) | não (default sklearn 1.7) |
| `bootstrap` | True | não (default sklearn) |
| `criterion` | `'gini'` | não (default sklearn) |
| `oob_score` | False | não (default sklearn) |
| `warm_start` | False | não (default sklearn) |

### Tabela resumida — hiperparâmetros RF (explícitos vs default)

| Hiperparâmetro | Valor no projeto |
|----------------|------------------|
| Árvores | 300 |
| Peso de classe | balanced_subsample |
| Reprodutibilidade | random_state=42 |
| Paralelismo | todos os núcleos (`n_jobs=-1`) |
| Profundidade / folhas / max_features internos | defaults sklearn |

---

## 4. Estratégia de treinamento e validação

### Split

| Modo | Descrição | `random_state` | Fonte |
|------|-----------|----------------|--------|
| **`temporal_holdout`** (padrão shadow/modular) | Ordena por `registration_datetime` (UTC); últimos **20%** = teste | 42 só no `random_holdout` | `_compute_split_indices` |
| **`random_holdout`** | `train_test_split` estratificado | **42** | idem |
| **`stratified_kfold`** | CV com `shuffle=True`, `random_state=42` | 42 | `run_cross_validation` |
| **`walk_forward`** | Partições temporais crescentes | não identificado (sem shuffle explícito) | `run_cross_validation` |

| Parâmetro | Default |
|-----------|---------|
| `test_size` | **0.2** |
| `time_col` | **`registration_datetime`** |

### Tamanhos observados (exemplo versionado)

| Experimento | `n_samples` (elegíveis) | `n_classes` | Teste ≈ 20% | Fonte |
|-------------|-------------------------|-------------|---------------|--------|
| Shadow v2-stable, `--use-text` | **1585** | **19** | **~317** (inferido) | `v2_stable_from_2025_01/shadow_mode_metrics.json` |
| Features texto+CIAP nesse run | 15008 + 36 colunas CIAP | — | — | idem |

Tamanhos exatos treino/teste **não** são persistidos no JSON de métricas — **lacuna**.

### Leakage guard

| Item | Valor | Fonte |
|------|-------|--------|
| Função | `inspect_leakage` | `leakage_guard.py` |
| Colunas inspecionadas | `primary_text` + nomes de features CIAP | `run_experiment` |
| Critérios de falha | Colunas com tokens proibidos (`resolved`, `outcome`, …); `registration_datetime` ausente; >5% datas inválidas | `leakage_guard.py` |
| Relatório | `leakage_report_shadow_mode.json` (default path) | CLI `--leakage-report-output` |
| Modo estrito | `--strict-leakage-check` → `RuntimeError` se `ok=False` | CLI |

O guard **não** verifica vazamento rótulo↔feature automaticamente; é heurística de colunas e tempo.

### Suporte mínimo por classe

`min_label_count=5`: classes com frequência &lt; 5 removidas antes do treino (`build_classification_table`).

---

## 5. Estratégia de predição / inferência

### Probabilidades

1. `proba = clf.predict_proba(x_test)` — apenas classes vistas no treino (`clf.classes_`).
2. `proba_full` preenche matriz com dimensão `len(le.classes_)` para `top_k_accuracy_score` e Brier.

### Top-1 vs sugestões

| Saída | Como é obtida |
|-------|----------------|
| **`y_pred_top1_model`** | `clf.predict` (argmax implícito nas árvores) |
| **Lista de sugestões** | `suggest_labels_with_threshold(probs=row, ...)` por linha |
| **`y_pred_top1_threshold`** | Primeiro item da lista, ou `"Sem sugestao"` se fallback |

### Função `suggest_labels_with_threshold` (`inference.py`)

1. Se `probs` vazio → `["Sem sugestão"]` (string default `"Sem sugestão"`; runners usam **`"Sem sugestao"`** sem acento).
2. Se `max(prob) < low_confidence_threshold` → fallback.
3. Índices com `prob >= threshold`; se nenhum → fallback.
4. Ordenação por probabilidade **decrescente** (`idx.sort(key=..., reverse=True)`).
5. Truncamento a **`top_k`** primeiros índices qualificados.
6. **Empates:** desempate pela ordem estável do `numpy.where` + sort por float (sem regra clínica adicional).
7. **Limiar por classe:** **não identificado** (limiar global único).

### Parâmetros padrão de limiar (shadow)

| Parâmetro | Default shadow CLI | Modular A6 | Fonte |
|-----------|-------------------|------------|--------|
| `threshold` | **0.35** | **0.20** (default função `run_scenario`) | argparse / assinatura |
| `low_confidence_threshold` | **0.25** | **0.25** | idem |
| `top_k` | **3** | **3** | idem |

### Tabela resumida — fallback / top-k

| Regra | Condição | Resultado |
|-------|----------|-----------|
| Baixa confiança global | `max(p) < τ_baixa` (0,25) | `Sem sugestao` |
| Nenhuma classe aceita | ∀c: p(c) &lt; τ (0,35 shadow) | `Sem sugestao` |
| Aceite | p(c) ≥ τ | até **k=3** especialidades, ordenadas |
| Métrica `fallback_rate` | fração de linhas com lista `== ["Sem sugestao"]` | `shadow_mode_metrics.json` |
| `avg_suggestions_count` | média de \|lista\| (0 se fallback) | idem |

---

## 6. Fallback e robustez

### Texto vazio

Excluído na montagem da tabela (`primary_text` length 0).

### Ausência de features CIAP

`RuntimeError`: *"Nenhuma feature CIAP foi extraida"* se `code_dict` gera 0 colunas.

### Cenário modular sem features

`RuntimeError`: *"Cenario X sem features ativas"* se todos os blocos desligados.

### Exceções que abortam

| Situação | Comportamento |
|----------|----------------|
| `strict_leakage_check` + leakage | `RuntimeError` |
| Split temporal inválido | `ValueError` |
| `validation_mode` desconhecido | `ValueError` |
| `probs`/`labels` incompatíveis em `inference` | `ValueError` |

### Validações automáticas adicionais

- `classification_report(..., zero_division=0)`.
- Varredura de limiares: `--threshold-grid` (re-treina por threshold; artefato `shadow_mode_threshold_grid.csv`).
- Política operacional opcional: `build_operational_explanation_probs` → `block_for_human_review` (Cardiologia/Neurologia quando `--critical-classes` informado).

---

## 7. Artefatos e métricas

### Shadow mode (`--output-dir`)

| Arquivo | Conteúdo |
|---------|----------|
| `shadow_mode_metrics.json` | Métricas agregadas + protocolo |
| `shadow_mode_predictions.csv` | `y_true`, `y_pred_top1_model`, `y_pred_top1_threshold`, `suggestions` (JSON), `fallback`, opcional explicação operacional |
| `shadow_mode_explanations.csv` | SHAP local (`--explain`) |
| `shadow_mode_threshold_grid.csv` | Sweep de τ (`--threshold-grid`) |
| `shadow_mode_cv_folds.csv` / `shadow_mode_cv_summary.json` | CV (`--cv-folds` &gt; 1) |
| `leakage_report_shadow_mode.json` | Relatório leakage |

### Métricas em `shadow_mode_metrics.json`

| Grupo | Campos |
|-------|--------|
| Qualidade | `accuracy`, `macro_f1`, `weighted_f1`, `top3_accuracy`, `cohen_kappa`, `brier_score` |
| Segurança / operação | `fallback_rate`, `fallback_count`, `avg_suggestions_count`, `critical_recall_macro` (se `--critical-classes`) |
| Latência | `latency_p50_ms`, `latency_p95_ms` (amostra até 200 linhas, `predict_proba` por caso) |
| Features | `n_features_text`, `n_features_ciap`, `feature_mode` (`text+ciap` \| `ciap-only`) |
| Rastreio | `validation_mode`, `test_size`, `time_col`, `threshold`, `low_confidence_threshold`, `top_k` |

### Modular (`run_modular_scenarios.py`)

| Arquivo | Conteúdo |
|---------|----------|
| `modular_scenarios_summary_{temporal\|random}.csv` | Uma linha por cenário A1/A3/A5/A6/A9 |
| `modular_scenarios_summary_{temporal\|random}.json` | Idem |

Métricas por cenário: `accuracy`, `macro_f1`, `weighted_f1`, `fallback_rate` (só A6), contagem de features por bloco.

### Não gerados pelo pipeline TF-IDF+RF

| Artefato | Status |
|----------|--------|
| Matriz de confusão exportada | **não identificado** no runner |
| `per_class_metrics.csv` | **não identificado** (só dict interno do `classification_report`) |
| Modelo serializado (`.pkl`) | **não identificado** |

### SHAP / interpretabilidade

| Modo | Quando | Método |
|------|--------|--------|
| `--explain` | opcional | `shap.TreeExplainer`, top features por classe predita, máx. `--max-explain-rows` (default **40**) |
| `--operational-explain` | opcional | JSON leve sem SHAP (`operational_explain.py`) |

Dependência: `shap==0.48.0` (`requirements.txt`).

---

## 8. Relação com shadow mode e SADC

| Pergunta | Resposta |
|----------|----------|
| Este pipeline é o baseline do shadow mode? | **Sim.** `run_shadow_mode_experiment.py` implementa o baseline supervisionado (RF + features esparsas). TF-IDF entra com **`--use-text`**; sem a flag, o modo padrão é **somente CIAP** (`feature_mode: ciap-only`). |
| Conexão com o SADC | O **SADC** (*Sistema de Apoio à Decisão Clínica*) é o módulo de apoio à regulação descrito nos fluxos (`docs/figures/...`). O shadow mode **simula** execução paralela desse apoio (predição + limiares + métricas), **sem impactar** o atendimento real (`SHADOW_MODE_ARCHITECTURE.md`). |
| Top-k para revisão humana? | **Sim:** até 3 especialidades por caso quando os limiares são atingidos; caso contrário **`Sem sugestao`**. |
| Abstenção / fallback | **Sim**, por desenho (`inference.py`, política documentada em `FALLBACK_EXCECOES_EXPERIMENTOS.md`). |
| Alinhamento modular | Cenário **A6** ≈ texto + ontologia + contexto + fallback; shadow com `--use-text` ≈ texto + CIAP + fallback (sem bloco contexto tabular do A5). **A1** = baseline TF-IDF puro (sem CIAP). |

---

## 9. Parágrafo pronto para a dissertação

O pipeline baseline de classificação de especialidades combina representação lexical e estruturada do relato clínico. Para cada solicitação concluída, constrói-se o campo `primary_text` pela concatenação normalizada dos trechos de prontuário; sobre o conjunto de treino, aplica-se `TfidfVectorizer` com n-gramas de 1–2, `min_df=2`, `sublinear_tf` e limite de dimensionalidade (`max_features` entre 8 000 e 20 000 conforme o experimento). Em paralelo, códigos CIAP-2 mencionados no texto são codificados de forma esparsa (`code_dict`) e concatenados ao bloco TF-IDF. Um `RandomForestClassifier` com 300 árvores, `class_weight=balanced_subsample` e `random_state=42` é treinado em regime de rótulo único (`specialty_label`), com validação preferencialmente temporal (`registration_datetime`, 80/20). Na inferência, além do top-1 do modelo, emprega-se `predict_proba` e uma política de limiares duplos (τ e τ_baixa) para emitir até três sugestões ordenadas ou a abstenção “Sem sugestão”, permitindo monitorar `fallback_rate` e latência em experimentos de *shadow mode* alinhados ao papel de apoio do SADC, sem substituir a decisão da regulação.

---

## 10. Lacunas e informações não encontradas

1. **Tamanhos exatos** `n_train` / `n_test` por execução (não exportados nos JSONs).
2. **Matriz de confusão** e métricas **por classe** em CSV (apenas agregados no JSON).
3. **Persistência do modelo** treinado (pickle/joblib) — não implementada nos runners.
4. **`max_df`**, **`norm`**, **`use_idf`**, **`smooth_idf`** — não redefinidos; assumir defaults sklearn 1.7.1.
5. **Stopwords** clínicas ou PT-BR — não utilizadas.
6. **Limiares por especialidade** — não existem; só globais.
7. **Recorte temporal ≥ 2025-01** — depende do arquivo de entrada, não do runner RF.
8. **Versão exata do sklearn** em cada run — não registrada no `shadow_mode_metrics.json` (pin em `requirements.txt`: 1.7.1).
9. Diferença de acentuação: código de fallback `"Sem sugestao"` vs docstring `"Sem sugestão"` em `inference.py`.
10. Shadow **default CLI** sem `--use-text` **não** usa TF-IDF; para baseline “texto + CIAP” é obrigatório passar `--use-text`.

---

## Referência rápida de comandos

```bash
# Shadow: baseline texto + CIAP + fallback (holdout temporal)
python teleconsultations/run_shadow_mode_experiment.py \
  --use-text --validation-mode temporal_holdout --test-size 0.2 \
  --output-dir teleconsultations/processed/experiments/MINHA_RODADA

# Modular: comparação A1–A9
python teleconsultations/run_modular_scenarios.py \
  --validation-mode temporal_holdout --max-text-features 8000
```
