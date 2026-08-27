# Experimentos do Pipeline de Teleconsultas

## Objetivo
Documentar como executamos, avaliamos e comparamos os experimentos do pipeline de sugestao de especialidade/CIAP-2 em shadow mode.

## Scripts principais
- `teleconsultations/run_shadow_mode_experiment.py`: experimento baseline com metricas, predicoes, threshold grid, explicabilidade (SHAP) e validacao cruzada.
- `teleconsultations/run_modular_scenarios.py`: comparacao entre cenarios modulares (A1/A3/A5/A6/A9).
- `teleconsultations/prepare_real_dataset.py`: gera dataset de treino/classificacao a partir do export interno.
- `teleconsultations/run_lora_embedding_rf_experiment.py`: pipeline alternativo com extracao de embeddings do Qwen+LoRA, treinamento de RandomForest e explicabilidade SHAP.

## Modos de validacao
- `temporal_holdout`: treino no passado e teste no periodo mais recente.
- `random_holdout`: split aleatorio estratificado.
- `stratified_kfold`: CV estratificada (baseline).
- `walk_forward`: CV temporal incremental.

## Artefatos gerados
Diretorio padrao: `teleconsultations/processed/experiments/`

- `shadow_mode_metrics.json`: metricas agregadas do experimento.
- `shadow_mode_predictions.csv`: predicoes por amostra.
- `shadow_mode_explanations.csv`: explicacoes locais por amostra (quando `--explain`).
- `shadow_mode_threshold_grid.csv`: varredura de thresholds.
- `shadow_mode_cv_folds.csv`: metricas por fold.
- `shadow_mode_cv_summary.json`: resumo consolidado da CV.
- `modular_scenarios_summary_temporal.csv|json`: comparacao entre cenarios (split temporal).
- `modular_scenarios_summary_random.csv|json`: comparacao entre cenarios (split aleatorio).
- `lora_embedding_rf_*/lora_embedding_rf_metrics.json`: metricas do experimento LoRA embeddings + RF.
- `lora_embedding_rf_*/lora_embedding_rf_predictions.csv`: predicoes por amostra do RF.
- `lora_embedding_rf_*/lora_embedding_rf_explanations.csv`: explicabilidade SHAP no espaco de embeddings.

## Comandos de referencia
Executar baseline em holdout temporal:

```bash
python teleconsultations/run_shadow_mode_experiment.py --validation-mode temporal_holdout --use-text
```

Executar varredura de limiar:

```bash
python teleconsultations/run_shadow_mode_experiment.py --threshold-grid "0.15,0.2,0.25,0.3,0.35"
```

Executar cenarios modulares:

```bash
python teleconsultations/run_modular_scenarios.py --validation-mode temporal_holdout
```

Executar experimento Qwen + LoRA embeddings + RF + SHAP (full):

```bash
python teleconsultations/run_lora_embedding_rf_experiment.py --config configs/lora/v2_lite_qwen25_3b.json --explain --batch-size 2 --max-length 384 --output-dir teleconsultations/processed/experiments/lora_embedding_rf_full
```

## Boas praticas operacionais
- Comparar sempre macro-F1, weighted-F1 e fallback_rate.
- Nao otimizar apenas acuracia; acompanhar cobertura e risco de sugestao indevida.
- Manter rastreabilidade de modo de validacao e parametros no resultado salvo.

## Protocolo de atualizacao de modelos (SLM)
Objetivo: incorporar modelos mais recentes (ex.: Qwen 3.6) sem perder comparabilidade historica.

### Regras de governanca
- Congelar benchmark atual como `v1_baseline_congelado`.
- Nunca substituir baseline antigo sem rodada comparativa paralela.
- Registrar para cada rodada: `model_name`, `model_revision`, data, seed, modo de validacao e thresholds.
- Usar os mesmos dados, mesmos splits e mesmas metricas entre modelos.

### Cenarios obrigatorios por rodada
- **C1 - Baseline congelado**: modelo atual sem alteracoes.
- **C2 - Modelo recente sem LoRA**: checkpoint mais novo, mesma pipeline.
- **C3 - Modelo recente + LoRA**: fine-tuning supervisionado com dados reais internos.
- **C4 - Ablacao de fallback**: com e sem fallback para medir risco operacional.
- **C5 - E2E shadow mode**: fluxo completo com dados reais e comparacao com decisao humana.

### Criterios de sucesso
- `macro_f1` e `weighted_f1` maiores ou iguais ao baseline.
- `fallback_rate` igual ou menor (ou justificativa clinica clara se maior).
- estabilidade em validacao temporal e walk-forward (nao apenas random).
- custo/tempo de inferencia operacionalmente viavel.

### Criterio de promocao
Promover novo modelo para candidato principal apenas se:
- ganho consistente em pelo menos 2 modos de validacao;
- nao piorar indicadores de seguranca (fallback indevido, baixa cobertura);
- documentacao completa dos artefatos e hiperparametros.

## Plano E2E com SLM + LoRA (dados reais)
Este caminho e recomendado para seu trabalho porque mede impacto real no contexto do pipeline.

### Fase 1 - Preparacao
- consolidar dataset real com `prepare_real_dataset.py`;
- definir split temporal fixo para reprodutibilidade;
- separar conjunto de teste cego (nao usado no treino LoRA).

### Fase 2 - Treino LoRA
- treinar LoRA sobre o SLM recente (ex.: Qwen 3.6) com log de hiperparametros;
- registrar variacoes de rank/alpha/dropout e quantidade de epocas;
- salvar checkpoints e metadata de treino.

### Fase 3 - Avaliacao comparativa
- comparar `Baseline`, `SLM recente`, `SLM recente + LoRA` nos mesmos cenarios;
- medir: `accuracy`, `macro_f1`, `weighted_f1`, `top3_accuracy`, `fallback_rate`, `kappa`;
- analisar erro clinico por classe e por tipo de ambiguidade.

### Fase 4 - Shadow mode E2E
- executar em shadow mode com dados reais de fluxo;
- comparar sugestao automatica vs decisao final humana;
- produzir relatorio de impacto para o mestrado com ganhos, riscos e limitacoes.

## Template minimo de registro por experimento
- `experiment_id`: ex. `v2_qwen36_lora_temporal`
- `base_model`: nome no Hugging Face
- `revision`: tag/commit exato do modelo
- `lora`: on/off + hiperparametros
- `data_snapshot`: identificador do recorte de dados
- `validation_mode`: temporal/random/walk-forward
- `metrics`: macro_f1, weighted_f1, fallback_rate, top3_accuracy, kappa
- `decision`: aprovado/reprovado para proxima fase

## Registro adicional da rodada (Qwen + LoRA embeddings + RF + SHAP)
- `experiment_id`: `v2_lite_qwen25_3b_lora_lora_embedding_rf`
- `run_id`: `lora_embedding_rf_full` (temporal_holdout, full)
- `base_model`: `Qwen/Qwen2.5-3B-Instruct`
- `adapter`: `v2_lite_qwen25_3b_lora_full/adapter`
- `n_train=1264`, `n_test=316`, `embedding_dim=2048`
- `accuracy=0.7152`, `top3_accuracy=0.8861`, `macro_f1=0.3990`, `weighted_f1=0.6738`, `critical_recall_macro=0.4688`
- `latency_p50_ms=57.80`, `latency_p95_ms=61.97`
- `status`: concluido com SHAP gerado (`lora_embedding_rf_explanations.csv`)
- `nota tecnica`: corrigido mapeamento de classe na etapa SHAP para usar `pred` codificado (compatibilidade com `RandomForest.classes_`).

## Validacao rapida do pipeline gerativo (LoRA, sem retreino)

Objetivo: checar carregamento do adapter, geracao no holdout temporal truncado e colunas de explicabilidade operacional discreta antes de uma rodada `full` demorada.

Comando (smoke `n=5`, usa por padrao `.../v2_lite_qwen25_3b_lora_full/adapter`):

```bash
python teleconsultations/train_lora_hf.py --config configs/lora/v2_lite_qwen25_3b.json --eval-only --max-eval-samples 5 --operational-explain-generation --device cuda
```

Rodada documentada (2026-04-29): `exit_code=0`; artefatos em `teleconsultations/processed/experiments/v2_latest_slm_lora/v2_lite_qwen25_3b_lora_eval_only_n5_{metrics.json,predictions.csv}`; `latency_p50_ms` ~1547, `latency_p95_ms` ~2051 (apenas inferencia nos 5 primeiros casos do eval temporal); politica de bloqueio para classe critica exercitada em 1/5 linhas (`generation_operational_blocked_rate=0.2`). Metricas agregadas nesse subconjunto nao substituem o relatorio do `full`.

Treino completo gerativo com explicabilidade anexada (para capítulo / artefatos finais):

```bash
python teleconsultations/train_lora_hf.py --config configs/lora/v2_lite_qwen25_3b.json --mode full --operational-explain-generation --device cuda
```
