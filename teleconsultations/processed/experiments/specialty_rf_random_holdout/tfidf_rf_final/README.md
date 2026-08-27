# TF-IDF-only + Random Forest — retained classical baseline

This directory is the **retained / current** classical baseline for the master's specialty-classification experiment: TF-IDF on `primary_text` + Random Forest, without a CIAP indicator block and without confidence-threshold fallback.

Metric values below were **not** edited. Historical fields in `experiment_config.json` (for example `candidate_for`) record how the artifact was originally generated and were left unchanged.

`specialty_rh_tfidf_rf_*` remains as provenance of an earlier text+CIAP iteration and is not the current baseline.

## Pipeline

- Split `split_20260529_193236`: treino 350, teste 1315, 14 classes
- Input: somente `primary_text`
- TF-IDF: ngram (1,2), max_features=20000, min_df=2, sublinear_tf=True
- Atributos TF-IDF apos fit: **5292**
- RF: 300 arvores, balanced_subsample, random_state=42, n_jobs=-1
- Decisao: argmax / predict(); cobertura 100%; sem CIAP/CID

## Metricas globais

- Accuracy 0.7422
- Macro-Precision 0.5935
- Macro-Recall 0.7049
- Macro-F1 0.6240
- Weighted-F1 0.7548

## Comparacao de pipelines (mesmo holdout)

| pipeline | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct base | 0.7764 | 0.6737 | 0.8169 | 0.6860 | 0.7920 |
| Qwen2.5-3B-Instruct + QLoRA | 0.7407 | 0.6471 | 0.7954 | 0.6709 | 0.7670 |
| Gemma-2-2B-IT + QLoRA | 0.6966 | 0.6623 | 0.7314 | 0.6553 | 0.7428 |
| TF-IDF + Random Forest | 0.7422 | 0.5935 | 0.7049 | 0.6240 | 0.7548 |
| Phi-3.5-mini-instruct + QLoRA | 0.6411 | 0.5392 | 0.6178 | 0.5398 | 0.6703 |

## McNemar (correcao de continuidade, alpha=0.05)

### G2 Qwen-7B vs TF-IDF-only RF: chi2=4.5768, p=0.0324071, significativo=True, melhor=Qwen2.5-7B-Instruct base
ambos corretos=787; A certo B errado=234; A errado B certo=189; ambos errados=105
Historico (RF+codigos): p=0.000812344, significativo=True

### G4 Qwen-3B QLoRA vs TF-IDF-only RF: chi2=0.0023, p=0.96189, significativo=False, melhor=TF-IDF-only + Random Forest
ambos corretos=756; A certo B errado=218; A errado B certo=220; ambos errados=121
Historico (RF+codigos): p=0.273956, significativo=False

## RF vs variante com codigos extraidos

| Configuracao RF | Accuracy | Macro-F1 | Weighted-F1 |
| --- | ---: | ---: | ---: |
| TF-IDF + codigos extraidos + RF | 0.7224 | 0.6065 | 0.7362 |
| TF-IDF-only + RF | 0.7422 | 0.6240 | 0.7548 |

Os 'codigos CIAP' eram extraidos por regex do primary_text; nao eram campo estruturado.
