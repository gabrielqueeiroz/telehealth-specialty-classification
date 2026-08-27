# Ablacao TF-IDF-only (sem 36 features CIAP)

Nao substitui `specialty_rh_tfidf_rf_*`.

## Comparacao (argmax)

| Metrica | TF-IDF + CIAP + RF | TF-IDF-only + RF | Diferenca |
| --- | ---: | ---: | ---: |
| Accuracy | 0.7224 | 0.7422 | +0.0198 |
| Macro-Precision | 0.5749 | 0.5935 | +0.0187 |
| Macro-Recall | 0.6955 | 0.7049 | +0.0094 |
| Macro-F1 | 0.6065 | 0.6240 | +0.0174 |
| Weighted-F1 | 0.7362 | 0.7548 | +0.0186 |

Predicoes que mudaram: **118 / 1315**. Correto→incorreto: 25. Incorreto→correto: 51.

Casos de teste com algum CIAP extraido: 68/1315 (5.2%). Codigos CIAP tambem presentes no vocabulario TF-IDF: 5/36.
