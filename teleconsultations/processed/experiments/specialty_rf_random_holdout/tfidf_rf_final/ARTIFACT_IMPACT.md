# Inventário de impacto — baseline TF-IDF-only (não substitui históricos)

> **Status atual (documentação):** `tfidf_rf_final` foi promovido a baseline clássico retido por decisão metodológica (pipeline textual TF-IDF + RF). Este inventário foi gerado quando o artefato ainda era candidato e **não foi reescrito**. A promoção está na documentação corrente (`README.md`, `PIPELINES_RESULTADOS_FINAIS.md`, `pipelines_final_aggregate.csv`). Os campos históricos em `experiment_config.json` foram preservados.

Gerado com `scripts/consolidate_tfidf_rf_final_baseline.py`.
Pasta canônica antiga: `specialty_rf_random_holdout/specialty_rh_tfidf_rf_*`.
Artefato retido: `specialty_rf_random_holdout/tfidf_rf_final/`.

## Artefatos que dependem do RF anterior

| Artefato | Depende do RF anterior? | Precisa ser regenerado? | Novo artefato |
| --- | --- | --- | --- |
| `specialty_rh_tfidf_rf_metrics.json` | sim (canônico antigo) | preservar | `tfidf_rf_final/metrics.json` |
| `specialty_rh_tfidf_rf_predictions.csv` | sim | preservar | `tfidf_rf_final/predictions.csv` |
| `tfidf_rf_no_fallback/` | sim (argmax do RF+códigos) | não; ablação de decisão | permanece |
| `tfidf_rf_text_only/` | sim (mesma ablação textual) | opcional; agora duplicado em `tfidf_rf_final` | `tfidf_rf_final/` |
| `specialty_pipelines/PIPELINES_RESULTADOS_FINAIS.md` | sim | sim, quando a dissertação for atualizada | `tfidf_rf_final/README.md` + `pipelines_comparison.csv` |
| `specialty_pipelines/pipelines_final_aggregate.csv` | sim | sim (não sobrescrito) | `tfidf_rf_final/pipelines_comparison.csv` |
| `specialty_pipelines/MCNEMAR_HOLDOUT.md` / `mcnemar_holdout_results.json` | G2 e G4 | sim (não sobrescrito) | `tfidf_rf_final/mcnemar_g2_g4.json` |
| `scripts/run_mcnemar_specialty_holdout.py` | aponta para CSV antigo | atualizar path só quando promover o baseline | — |
| `specialty_pipelines/ANALISE_POR_ESPECIALIDADE.md` | sim | sim | `tfidf_rf_final/per_class.csv` e `per_class_vs_qwen7b_qwen3bqlora.csv` |
| `scripts/export_per_specialty_analysis.py` | path RF antigo | atualizar path na promoção | — |
| `specialty_pipelines/ANALISE_DE_ERROS.md` | sim (`y_pred_model`) | sim | `tfidf_rf_final/confusion_pairs.csv` |
| `scripts/export_error_analysis.py` | path RF antigo | atualizar path na promoção | — |
| `specialty_pipelines/VIABILIDADE_OPERACIONAL.md` | Acc/F1/fallback RF | sim (fallback 61,7% deixa de aplicar ao candidato) | métricas em `metrics.json` |
| `scripts/export_operational_viability.py` | metrics JSON antigo | atualizar na promoção | — |
| `scripts/export_pipelines_final_summary.py` | metrics JSON antigo | atualizar na promoção | — |
| `scripts/build_prfn_fallback_tables.py` | RF+threshold | não para o candidato (sem fallback) | — |
| `scripts/build_rf_metrics_cm.py` | `y_pred_model` | sim | `tfidf_rf_final/confusion_matrix.csv` |
| `specialty_demog_comparison/tabela_RF_sem_demog_*` | RF+códigos+fallback | não misturar com demog; regenerar só o eixo sem-demog se promover | — |
| `docs/tabela_specialty_rh_lora_vs_base.md` | 72,2% / 0,607 / 61,7% | sim | números em `metrics.json` |
| `docs/PROTOCOLO_SPECIALTY_DEMOG.md` | mesma linha | sim | idem |
| `docs/pipeline_tfidf_rf_metodologia.md` | descreve CIAP + thresholds | ressalva metodológica | auditoria CIAP já feita |
| `docs/FALLBACK_EXCECOES_EXPERIMENTOS.md` | política 0,25/0,35 | não apagar; deixar como política operacional histórica | — |
| `docs/tabela_slide_pipelines_parcial.md` | outro protocolo (shadow n=317) | não (coorte diferente) | — |
| Figuras `specialty_demog_comparison/figures/confusion_RF_sem_demog_*` | sim | regenerar na promoção | matriz CSV nova |
| LoRA/SLM predictions e metrics | não | não reexecutar | — |

## Dissertação / docs (não editados)

Não há `.tex` de capítulo de resultados do holdout 14 classes além dos arquivos em `docs/` e `specialty_pipelines/`. Trechos a atualizar quando houver promoção:

| Arquivo/Seção | Trecho ou resultado atual | Por que ficou obsoleto | Novo valor/informação necessária |
| --- | --- | --- | --- |
| `PIPELINES_RESULTADOS_FINAIS.md` tabela principal | Acc 0,722; macro-F1 0,607; W-F1 0,736; fallback 61,7% | baseline textual candidato | 0,7422; 0,6240; 0,7548; cobertura 100%; sem fallback na decisão |
| idem ranking macro-F1 | 4º lugar 0,607 | F1 sobe; ranking 14 classes ainda atrás de Qwen7B, Qwen3B QLoRA e Gemma | reportar 0,624 e nova ordem |
| idem ranking accuracy | 3º (72,2%) | RF 74,22% supera Qwen3B QLoRA 74,07% por 2 casos; McNemar G4 NS | Acc 0,7422; não declarar superioridade vs QLoRA |
| idem latência/fallback | “fallback 61,7% / Sem sugestão” | decisão do candidato é argmax | cobertura 100%; limiares ficam só como política operacional histórica |
| `MCNEMAR_HOLDOUT.md` G2 | χ²=11,21; p=0,0008 | predições RF mudaram | χ²=4,577; p=0,0324; ainda significativo a 0,05; Qwen7B melhor |
| `MCNEMAR_HOLDOUT.md` G4 | p=0,274; QLoRA melhor Acc | Acc RF agora 0,742 vs 0,741 | p=0,962; NS; empate estatístico |
| `ANALISE_POR_ESPECIALIDADE.md` | P/R/F1 do `y_pred_model` + nota 61,7% | novas predições | `per_class.csv` |
| `ANALISE_DE_ERROS.md` | confusões do RF antigo | pares mudam | `confusion_pairs.csv` |
| `VIABILIDADE_OPERACIONAL.md` | F1 0,607; fallback 62% | candidato sem abstenção | Acc 0,742; F1 0,624; cobertura 1 |
| `docs/tabela_specialty_rh_lora_vs_base.md` | 72,2% / 0,607 / 61,7% | idem | 74,2% / 0,624 / fallback n/a |
| `docs/PROTOCOLO_SPECIALTY_DEMOG.md` | mesma linha | idem | idem |
| `docs/pipeline_tfidf_rf_metodologia.md` | CIAP concatenado + τ 0,25/0,35 | candidato é TF-IDF-only + argmax | descrever extração regex como ablação, não como CIAP clínico |
| Resumo/abstract (quando existirem esses números) | 0,607 / 72,2% / 61,7% | baseline mudou | 0,624 / 74,2% / cobertura 100% |
| Discussão “RF competitivo mas abstém” | fallback limita uso | não se aplica ao candidato | RF textual competitivo; Qwen7B ainda superior (McNemar) |
| Discussão CIAP no baseline | implica ontologia estruturada | códigos extraídos do texto | ressalva da extração automática |
