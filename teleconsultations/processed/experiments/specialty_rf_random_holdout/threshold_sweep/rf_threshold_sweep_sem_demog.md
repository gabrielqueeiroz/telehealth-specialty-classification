# TF-IDF + RF — sweep de threshold (sem demografia, texto + CIAP)

Holdout n=1315 | `low_confidence_threshold`=0.25 | `top_k`=3

Métricas nos casos **cobertos** (não abstidos): top-1 da lista com prob ≥ τ.

| τ | fallback rate | coverage | n cobertos | accuracy (cobertos) | macro-F1 (cobertos) |
|---:|---:|---:|---:|---:|---:|
| 0.10 | 33.5% | 66.5% | 874 | 82.2% | 0.704 |
| 0.15 | 33.5% | 66.5% | 874 | 82.2% | 0.704 |
| 0.20 | 33.5% | 66.5% | 874 | 82.2% | 0.704 |
| 0.25 | 33.5% | 66.5% | 874 | 82.2% | 0.704 |
| 0.30 | 49.2% | 50.8% | 668 | 86.7% | 0.751 |
| 0.35 | 61.8% | 38.2% | 503 | 90.7% | 0.777 |

_CSV: `teleconsultations\processed\experiments\specialty_rf_random_holdout\threshold_sweep\rf_threshold_sweep_sem_demog.csv`_
