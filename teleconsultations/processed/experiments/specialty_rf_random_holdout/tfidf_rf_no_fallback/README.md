# TF-IDF + RF sem fallback (`tfidf_rf_no_fallback`)

Execucao nova. Artefatos publicados `specialty_rh_tfidf_rf_*` nao foram alterados.

## Decisao

`y_hat = argmax P(y=i|x)` via `predict_proba`. Sem threshold 0.25/0.35 e sem `Sem sugestao`.

## Comparacao

| Metrica | RF com fallback | RF sem fallback | Diferenca |
| --- | --- | --- | --- |
| Accuracy | 0.3468 | 0.7224 | +0.3757 |
| Macro-Precision | 0.7638 | 0.5749 | -0.1889 |
| Macro-Recall | 0.3168 | 0.6955 | +0.3786 |
| Macro-F1 | 0.3999 | 0.6065 | +0.2066 |
| Weighted-F1 | 0.4701 | 0.7362 | +0.2660 |
| Cobertura | 0.3825 | 1.0000 | +0.6175 |
| Fallback rate | 0.6175 | 0.0000 | -0.6175 |

A coluna **RF com fallback** trata `Sem sugestao` como erro (abstenção ≠ rótulo verdadeiro). As metricas publicadas do experimento final (accuracy 0.7224, macro-F1 0.6065, weighted-F1 0.7362) ja usavam `clf.predict()` / `y_pred_model`.

Casos antes em fallback: **812 / 1315**. Com argmax publicado, 494 acertariam e 318 errariam.

## Validacoes

- all_ok: **True**
- `n_holdout`: OK — n=1315
- `n_train`: OK — n_train=350
- `n_classes`: OK — n_classes=14
- `class_distribution_test`: OK — {'Cardiologia': 227, 'Cirurgia Geral': 130, 'Dermatologia': 290, 'Endocrinologia': 51, 'Gastroenterologia': 16, 'Mastologia': 10, 'Nefrologia': 19, 'Neurologia Adulto': 33, 'Neurologia Pediátrica': 101, 'Oftalmologia': 266, 'Ortopedia e Traumatologia': 97, 'Pediatria': 49, 'Pneumologia': 15, 'Psiquiatria': 11}
- `case_id_order_vs_cohort_test`: OK — aligned with cohort_test.csv
- `case_id_order_vs_published_rf`: OK — aligned with specialty_rh_tfidf_rf_predictions.csv
- `y_true_vs_cohort_test`: OK — y_true matches specialty_label
- `holdout_vs_qwen7b_predictions`: OK — qwen7b n=1315 (row order; file has no case_id)
- `no_missing_predictions`: OK — missing=0
- `preds_in_14_classes`: OK — outside=[]
- `tfidf_rf_hyperparams_identical_to_published_script`: OK — {'rf': {'n_estimators': 300, 'random_state': 42, 'n_jobs': -1, 'class_weight': 'balanced_subsample'}, 'tfidf': {'ngram_range': [1, 2], 'max_features': 20000, 'min_df': 2, 'sublinear_tf': True}, 'n_features_text_new': 5292, 'n_features_text_prev': 5292, 'n_features_ciap_new': 36, 'n_features_ciap_prev': 36}
- `n_features_match_published`: OK — text 5292 vs 5292; ciap 36 vs 36
- `predict_equals_argmax_proba`: OK — n_disagree=0
- `retrain_matches_frozen_y_pred_model`: OK — n_disagree=0
