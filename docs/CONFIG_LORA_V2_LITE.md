# Configuracao LoRA v2-lite (RTX 3060 6GB)

## Base de decisao (resultados v1)
Referencias usadas:
- `teleconsultations/processed/experiments/v1_baseline_congelado/shadow_mode_metrics.json`
- `teleconsultations/processed/experiments/pipeline_benchmark_qwen3b_summary.json`

Sinais importantes do v1:
- baseline congelado com `feature_mode=text+ciap`, `macro_f1=0.4800`, `weighted_f1=0.7109`, `fallback_rate=0.3418`;
- no benchmark SLM, `qwen2.5_3b_q4` apresentou:
  - `valid_json_rate=0.7306`
  - `hallucination_rate=0.2472`
  - `consistency_jaccard_mean=0.8935`

Decisao para fase LoRA:
1. candidato principal: **Qwen2.5-3B-Instruct-Q4_K_M.gguf**
2. candidato secundario: **Phi-3.5-mini-instruct-Q4_K_M.gguf**

## Como o TF-IDF entra no processo atual
No pipeline de classificacao (`teleconsultations/run_shadow_mode_experiment.py`), o texto clinico e convertido em features com:
- `TfidfVectorizer(ngram_range=(1,2), max_features=20000, min_df=2, sublinear_tf=True)`
- essas features de texto sao concatenadas com features ontologicas CIAP (`code_dict`) antes do RandomForest.

Implicacao:
- o modelo atual do v1 nao e um SLM generativo;
- ele usa representacao estatistica de texto (TF-IDF) + CIAP para classificar especialidade;
- por isso, LoRA nao se aplica diretamente a esse classificador do v1.

## LoRA: onde aplicar na pratica
LoRA deve ser aplicado no fluxo SLM (gerativo/extracao), nao no RandomForest com TF-IDF.

Comparacao recomendada para manter rigor:
- manter v1 congelado como baseline oficial;
- medir `SLM base` vs `SLM + LoRA` no mesmo conjunto/split;
- reportar lado a lado com metricas do v1 (comparacao indireta de estrategia).

## Configuracao minima de treino LoRA (sugestao inicial)
Perfil para 6GB VRAM (foco em estabilidade):
- quantizacao: 4-bit (QLoRA)
- `lora_r`: 16
- `lora_alpha`: 32
- `lora_dropout`: 0.05
- `target_modules`: `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`
- `learning_rate`: 2e-4
- `num_train_epochs`: 2
- `per_device_train_batch_size`: 1
- `gradient_accumulation_steps`: 16
- `max_seq_length`: 1024 (subir para 1536 somente se couber)
- `warmup_ratio`: 0.03
- `weight_decay`: 0.0
- `lr_scheduler_type`: `cosine`
- `fp16`: true (ou `bf16` se suportado)
- `gradient_checkpointing`: true

## Dataset para LoRA
Sim: usar o **dataset polido**.

Regras:
- mesma logica de split temporal do v1;
- separar conjunto de teste cego;
- nao treinar com amostras de teste;
- versionar snapshot de dados no registry.

## Plano de execucao (curto)
1. Smoke LoRA (Qwen2.5-3B) com 5-10% dos dados.
2. Full LoRA (Qwen2.5-3B).
3. Smoke + Full LoRA (Phi-3.5-mini).
4. Escolher melhor `base vs lora`.
5. Rodar CPU vs GPU no melhor candidato.

## Metricas obrigatorias na comparacao base vs LoRA
- qualidade: `macro_f1`, `weighted_f1`, `top3_accuracy`, `cohen_kappa`, `brier_score`
- seguranca: `critical_recall_macro`, `fallback_rate`
- operacao: `latency_p50_ms`, `latency_p95_ms`
