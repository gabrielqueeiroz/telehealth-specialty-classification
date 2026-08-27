# TF-IDF + RF + CIAP (shadow mode) — resultados com e sem SHAP

**Apresentação parcial.** Não existe no repositório um run `v2_stable_from_2025_01` com `--explain` gravado. A linha **com SHAP** vem de `explainability_smoke/` (mesmo pipeline: `run_shadow_mode_experiment.py`, `text+ciap`, `TreeExplainer` + template NL).

## Tabela comparativa (classificação no holdout)

| Configuração | Artefato | n elegível | n teste (pred.) | Accuracy | Macro-F1 | Weighted-F1 | Top-3 | Fallback | Lat. p50 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF+RF+CIAP, **sem SHAP** (v2-stable) | `v2_stable_from_2025_01/shadow_mode_metrics.json` | 1585 | ~317 | 0,735 | 0,482 | 0,716 | 0,868 | 0,356 | 53 |
| TF-IDF+RF+CIAP, **com SHAP** (smoke) | `explainability_smoke/shadow_mode_metrics.json` | 1580 | 316 | 0,763 | 0,553 | 0,736 | — | 0,291 | — |

**Nota:** coortes ligeiramente diferentes (1585 vs 1580 elegíveis); métricas de classificação **não são estritamente comparáveis** linha a linha — use a linha v2-stable como referência de protocolo temporal e a linha SHAP como demonstração de explicabilidade.

---

## Explicabilidade SHAP (`--explain`)

| Campo | Valor (smoke) |
|---|---|
| Método | `shap_template_v1` |
| Features explicadas | TF-IDF (tokens) + contribuição local na classe **prevista** |
| Top features por caso | 5 (`explainability_top_features`) |
| Linhas em `shadow_mode_explanations.csv` | **316** (um SHAP por caso do teste) |
| Saída textual | `explanation_text_template` (template em português + top tokens) |

Exemplo de artefato: `teleconsultations/processed/experiments/explainability_smoke/shadow_mode_explanations.csv`  
Colunas: `row_idx`, `y_true`, `y_pred`, `pred_prob`, `top_features_json`, `explanation_text_template`.

**Outros runs SHAP (referência):**

| Run | Linhas SHAP | τ fallback | Observação |
|---|---:|---:|---|
| `explainability_snapshot_v1` | 40 | 0,35 | Subconjunto (`max_explain_rows`) |
| `explainability_multispecialty_smoke` | 20 | 0,20 | τ diferente; fallback 10,8% |

---

## Protocolo comum (ambos os pipelines)

- Modelo: `RandomForestClassifier` (300 árvores, `random_state=42`)
- Entrada: `TF-IDF(primary_text, ngram 1–2)` + `DictVectorizer(code_dict)` (CIAP)
- Fallback: `suggest_labels_with_threshold` — τ=0,35, τ_baixa=0,25, top_k=3
- Split smoke: ~20% teste (316 predições); v2-stable: `temporal_holdout` explícito

Documentação: `docs/pipeline_tfidf_rf_metodologia.md`, `teleconsultations/run_shadow_mode_experiment.py`.

---

## Leitura para a orientadora

1. **SHAP não altera o modelo** — só pós-hoc sobre o RF já treinado; métricas do smoke podem diferir do v2-stable por coorte/tamanho da base.
2. **Custo:** SHAP local por caso (TreeExplainer); smoke explicou **todos** os 316 testes — em produção costuma limitar (`--max-explain-rows`).
3. **Interpretação:** evidências são **tokens TF-IDF** (ex.: termos do relato), não conceitos clínicos nomeados — alinhar expectativa com a banca.
4. Para slide único: usar linha **v2-stable sem SHAP** para desempenho; mencionar SHAP como **camada opcional** com artefato de exemplo (`explanation_text_template`).
