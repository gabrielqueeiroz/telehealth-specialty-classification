# Configuração experimental e ambiente computacional

Relatório metodológico consolidado para a dissertação. Cada item indica a **fonte no repositório** quando disponível. Valores ausentes estão marcados como **não identificado**.

---

## 1. Hardware utilizado

| Item | Valor documentado | Fonte |
|------|-------------------|--------|
| CPU | AMD Ryzen 7 5800H (referência de projeto) | `teleconsultations/slm_benchmark_v2_stable_config.json` → `hardware_reference.cpu` |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU, **6144 MiB** VRAM | `slm_benchmark_v2_stable_config.json`; observação em execução (`nvidia-smi`) |
| RAM | **16 GB** (referência de projeto) | `slm_benchmark_v2_stable_config.json` → `hardware_reference.ram_gb` |
| Sistema operacional | **não identificado** (execuções locais em ambiente Windows observado nos logs de terminal) | logs de execução (caminhos `C:\Dev\...`) |
| CUDA | Usado em inferência SLM (Docker `server-cuda`), LoRA (HF 4-bit), downstream HF | `docker-compose.slm-benchmark.yml`, `train_lora_hf.py`, `run_qwen_specialty_downstream_eval.py` |
| CPU vs GPU | Comparado apenas no pipeline **LoRA classificação** (não no benchmark CIAP) | `v2_lite_qwen25_3b_lora_cpu_vs_gpu_metrics.json` |

### Limitações computacionais relevantes

- VRAM **6 GB** limita modelos 7B quantizados e contexto 4096 com offload quase total na GPU (`n_gpu_layers: 99`).
- Handoff LoRA reporta ~**5,9 / 6,1 GB** VRAM em treino/inferência Qwen 3B + LoRA (`docs/HANDOFF_V2_LORA_STATUS.md`).
- Benchmark SLM: Qwen 7B atingiu VRAM máx. observada ~**5635 MB** (`aggregate_summary.csv`).
- CPU no modo `cpu_vs_gpu` (LoRA): latência p50 ~**22,8 s** vs GPU ~**1,2 s** (316 casos).

---

## 2. Ambiente de software

### Tabela resumida hardware / software

| Componente | Versão / observação | Fonte |
|------------|---------------------|--------|
| Python | **não identificado** no pin do projeto (execuções locais: **3.13.5** observado) | `requirements.txt` sem pin; logs de terminal |
| PyTorch | **2.11.0+cu128** (observado em handoff LoRA) | `docs/HANDOFF_V2_LORA_STATUS.md` |
| Transformers | **não identificado** (sem pin em `requirements-lora.txt`) | `requirements-lora.txt` |
| PEFT | **0.19.1** (adapter salvo) | `v2_lite_qwen25_3b_lora_full/adapter/adapter_config.json` |
| bitsandbytes | listado, **sem versão** | `requirements-lora.txt` |
| scikit-learn | **1.7.1** | `requirements.txt` |
| pandas | **2.3.2** | `requirements.txt` |
| numpy | **2.2.6** | `requirements.txt` |
| SHAP | **0.48.0** | `requirements.txt` |
| llama.cpp (servidor) | Imagem Docker `ghcr.io/ggml-org/llama.cpp:server-cuda` | `docker-compose.slm-benchmark.yml` |
| llama-cpp-python | **não identificado** (benchmark usa HTTP server, não binding Python) | `scripts/run_slm_benchmark_v2_stable.py` |
| sentence-transformers | **não usado** (embeddings = último hidden state do Qwen+LoRA) | `run_lora_embedding_rf_experiment.py` |
| requests / psutil | usados no benchmark SLM | `scripts/run_slm_benchmark_v2_stable.py` |

### Arquivos de dependências

| Arquivo | Escopo |
|---------|--------|
| `requirements.txt` | Pipeline clássico (sklearn, pandas, shap, jupyter, langchain, etc.) |
| `requirements-lora.txt` | `torch`, `transformers`, `peft`, `bitsandbytes`, `datasets`, `accelerate`, `sentencepiece` (sem versões fixadas) |

---

## 3. Modelos e runtimes

### Tabela resumida modelos / runtimes

| Papel | Modelo | Quantização / runtime | Contexto | GPU layers |
|-------|--------|------------------------|----------|------------|
| Benchmark CIAP (5 SLMs) | TinyLlama 1.1B, Qwen2.5-3B/7B, Phi-3.5-mini, Llama-3.2-3B | **GGUF Q4_K_M** | **4096** | **99** (`n_gpu_layers`) |
| LoRA treino / avaliação HF | `Qwen/Qwen2.5-3B-Instruct` | **QLoRA 4-bit NF4** | treino: **max_seq_length 1024** | `device_map="auto"` (CUDA) |
| Downstream especialidade | mesmo HF + adapter PEFT | 4-bit NF4 | inferência: **max_new_tokens 48** | CUDA |
| Pipelines RF | N/A (TF-IDF + CIAP features) | — | — | CPU (`n_jobs=-1`) |

Arquivos GGUF (nomes): `teleconsultations/slm_benchmark_v2_stable_config.json` → `models[].gguf_file`.  
Caminho local típico dos pesos: `C:/slm-models/` (referência em `configs/lora/v2_lite_qwen25_3b.json` → `base_model_local_gguf`).

### Parágrafo para dissertação — GGUF/llama.cpp vs Hugging Face/PEFT

O estudo emprega **dois runtimes complementares** para a mesma família de modelos instruídos. No **benchmark de extração CIAP-2**, os cinco SLMs foram servidos via **llama.cpp** (`/completion` HTTP) sobre pesos **GGUF quantizados (Q4_K_M)**, com `n_gpu_layers=99` e contexto **4096 tokens**, priorizando inferência local reprodutível e medição de JSON válido, alucinação e consistência entre repetições. Já o **ajuste LoRA (QLoRA)** e a **avaliação downstream de especialidade** utilizam o ecossistema **Hugging Face Transformers + PEFT/bitsandbytes**, carregando `Qwen/Qwen2.5-3B-Instruct` em **4-bit NF4** e aplicando adaptadores treinados sobre representações causais do modelo. Essa separação é metodológica: **GGUF/llama.cpp** não aplica o adapter PEFT produzido no treino HF; portanto, a comparação “base vs +LoRA” em classificação de especialidade foi feita **no mesmo stack HF**, enquanto o benchmark semântico CIAP compara backbones GGUF sem LoRA. Os dois caminhos compartilham o mesmo modelo base conceitual (Qwen2.5-3B-Instruct), mas **não são numericamente equivalentes** (quantização, template de chat e API de geração diferem).

---

## 4. Configuração do benchmark SLM (extração CIAP-2)

| Parâmetro | Valor | Fonte |
|-----------|-------|--------|
| Coorte | **v2_stable**: `registration_datetime >= 2025-01-01`, `status=completed`, `min_label_count=5`, modo `single` | `slm_benchmark_v2_stable_config.json`, `benchmark_meta.json` |
| Coorte elegível | **1587** registros (antes da amostra) | `benchmark_meta.json` |
| Amostra | **120** casos, **estratificados** por `specialty_label` | `slm_benchmark_v2_stable_config.json` |
| `random_state` | **42** | idem |
| Inferências | **360** por modelo (120 × 3 runs) | `aggregate_summary.csv` |
| Backend | `llama_cpp_completion` (POST independente) | `slm_benchmark_v2_stable_config.json` |
| `temperature` | **0.2** | idem |
| `top_p` | **0.95** | idem |
| `top_k` | **40** | idem |
| `n_predict` | **256** | idem |
| `runs_per_case` | **3** | idem |
| `request_timeout_s` | **120** | idem |
| `force_json_object` | **true** | idem |
| `strict_ciap_filter` | **true** | idem |
| Chat multi-turno | **false** | idem |

**Prompt:** template `ciap_extraction_v1` em `benchmark_meta.json` / `scripts/run_slm_benchmark_v2_stable.py` (`PROMPT_TEMPLATE`).

### Métricas geradas

**Legado** (`scripts/run_slm_benchmark_v2_stable.py` → `aggregate_summary.csv`):  
`valid_json_rate`, `field_completeness_rate`, `ciap_valid_rate`, `hallucination_*`, `failure_timeout_rate`, latência (média, std, p50, p95), RAM/VRAM, `consistency_jaccard_mean`, `exact_consensus_rate_mean`.

**Rigorosas (recálculo pós-hoc):** `scripts/recalc_slm_benchmark_metrics_rigorous.py` → `aggregate_summary_rigorous.csv`:  
alucinação só sobre JSON válido; Jaccard sem `[]` vs `[]`; `semantic_coverage_rate`, `empty_response_rate`, `parse_failure_rate`, `jaccard_coverage_rate`, `jaccard_cases_excluded`.

### Artefatos de saída (run principal)

Diretório: `teleconsultations/processed/experiments/slm_benchmark_v2_stable_20260520_162846/`

| Artefato | Descrição |
|----------|-----------|
| `benchmark_meta.json` | Metadados, prompt, coorte, inferência |
| `sample_120_cases.csv` | `case_id`, `especialidade`, `primary_text`, `split`, `amostra` |
| `sample_specialty_distribution.csv` | Distribuição amostra vs coorte |
| `by_model/<id>/runs_detailed.csv` | 360 linhas / modelo |
| `by_model/<id>/consistency_by_case.csv` | Jaccard por caso |
| `by_model/<id>/raw_outputs/*.json` | Prompt + resposta bruta (opcional) |
| `aggregate_summary.csv` / `aggregate_summary_rigorous.csv` | Agregados |
| `metrics_diff_rigorous_vs_legacy.csv` | Diff métricas |
| `figures/*.png`, `tabela_resumo_benchmark.tex`, `RESUMO_BENCHMARK.md` | Figuras e LaTeX |

**Run ID / timestamp:** `20260520_162846` (`benchmark_meta.json`).

---

## 5. Avaliação Qwen base vs Qwen+LoRA (especialidade)

| Parâmetro | Valor | Fonte |
|-----------|-------|--------|
| Script | `scripts/run_qwen_specialty_downstream_eval.py` | — |
| Coorte avaliação | **v2-stable** (`>= 2025-01-01`) | `experiment_meta.json` |
| Casos avaliados | **317** (split test temporal) | idem |
| Treino temporal (v2) | **1270** / teste **317** | `training_audit` em `experiment_meta.json` |
| `test_size` | **0.2** | idem |
| Leakage (teste ∩ treino LoRA reproduzido) | **0** casos; `leakage_risk_flag: false` | idem |
| Vocabulário fechado | **19** especialidades normalizadas | idem |
| Inferências / caso | **1** | `one_inference_per_case: true` |
| Backbone HF | `Qwen/Qwen2.5-3B-Instruct` | idem |
| Adapter LoRA | `teleconsultations/processed/experiments/v2_latest_slm_lora/v2_lite_qwen25_3b_lora_full/adapter` | idem |
| Config treino LoRA | `configs/lora/v2_lite_qwen25_3b.json` | idem |
| `temperature` | **0.2** | `experiment_meta.json` |
| `top_p` | **0.95** | idem |
| `max_new_tokens` | **48** | idem |
| Quantização inferência | **4-bit NF4** (mesmo perfil QLoRA) | `train_lora_hf._load_model_tokenizer` |
| `primary_text_hash` | SHA-256 truncado (16 hex) por caso | `runs_detailed_*.csv` |

**Prompt:** template em `experiment_meta.json` → `eval_protocol.prompt_template`.

**Métricas:** accuracy, macro/weighted F1, balanced accuracy, valid/hallucination label rate, fallback, latência, VRAM/RAM; `per_class_metrics_*.csv`, `confusion_matrix_*.csv`.

**Resultados (run `20260520_205908`):** base macro-F1 **0,350**, +LoRA **0,506** (`aggregate_summary.csv`).

**Nota:** Não usa GGUF; comparação HF justa para LoRA (`backbone_note` em `experiment_meta.json`).

---

## 6. Treinamento LoRA / QLoRA

| Parâmetro | Valor | Fonte |
|-----------|-------|--------|
| Script | `teleconsultations/train_lora_hf.py` | — |
| Orquestrador | `teleconsultations/run_v2_lora_experiment.py` | — |
| Config | `configs/lora/v2_lite_qwen25_3b.json` | — |
| `experiment_id` | `v2_lite_qwen25_3b_lora` | idem |
| Base HF | `Qwen/Qwen2.5-3B-Instruct` | idem |
| Dataset (nome config) | `dataset_polido_temporal` | idem |
| Filtros treino | `status=completed`, `min_label_count=5`, `target_mode=single` | `train_lora_hf.py` |
| Split | **temporal_holdout**, `test_size=0.2` | config + `train_lora_hf._temporal_split` |
| Exemplos treino/teste (run full observada) | **não identificado** no JSON full (log de treino: **1264** train em stderr log) | `v2_latest_slm_lora/logs/v2_lite_qwen25_3b_full_*.stderr.log` |
| Avaliação pós-treino full | **n_eval=316** | `v2_lite_qwen25_3b_lora_full_metrics.json` |
| `num_train_epochs` | **2** | config |
| `per_device_train_batch_size` | **1** | config |
| `gradient_accumulation_steps` | **16** | config |
| `learning_rate` | **0.0002** | config |
| `max_seq_length` | **1024** | config |
| `lora_r` | **16** | config / adapter |
| `lora_alpha` | **32** | config / adapter |
| `lora_dropout` | **0.05** | config / adapter |
| `target_modules` | `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj` | config |
| 4-bit | `load_in_4bit=true`, `bnb_4bit_quant_type=nf4`, double quant **true**, compute **float16** | config |
| `lr_scheduler_type` | **cosine** | config |
| `warmup_ratio` | **0.03** | config |
| `weight_decay` | **0.0** | config |
| `gradient_checkpointing` | **true** | config |
| `fp16` | **true** (se CUDA) | config |
| `seed` | **42** | config |
| Otimizador | **não identificado** explicitamente (padrão Trainer HF) | — |
| Saída adapter | `teleconsultations/processed/experiments/v2_latest_slm_lora/v2_lite_qwen25_3b_lora_full/adapter` | adapter presente no repo |
| VRAM observada | ~**5,9 GB** durante treino | `HANDOFF_V2_LORA_STATUS.md` |

**Tarefa de treino:** classificação generativa de especialidade (instruction tuning), prompt interno `_mk_instruction` em `train_lora_hf.py` (diferente do prompt downstream com lista fechada).

**Observação coorte treino:** snapshot `teleconsultations/internal/teleconsultations_internal.csv` ou `data/internal/...` inclui registros **antes de 2025-01**; filtro `>= 2025-01` **não** está no código de treino (apenas na avaliação downstream v2-stable).

---

## 7. Pipelines clássicos e modulares

### 7.1 Shadow mode (`run_shadow_mode_experiment.py`)

| Item | Valor | Fonte |
|------|-------|--------|
| Modelo | `RandomForestClassifier(n_estimators=300, class_weight=balanced_subsample, random_state=42, n_jobs=-1)` | código |
| TF-IDF | `ngram_range=(1,2)`, `max_features=20000`, `min_df=2`, `sublinear_tf=True` | código (`--max-text-features` default 20000) |
| Features | TF-IDF(`primary_text`) + CIAP sparse (`code_dict`) se `--use-text` | código |
| Validação default | **temporal_holdout**, `test_size=0.2` | `--validation-mode` default |
| Thresholds | `threshold=0.35`, `low_confidence_threshold=0.25`, `top_k=3` | argparse defaults |
| Fallback | `Sem sugestao` via `suggest_labels_with_threshold` | `teleconsultations/inference.py` |
| Métricas | accuracy, top3, macro/weighted F1, kappa, critical recall, fallback, latência | código |
| Leakage guard | `inspect_leakage` + relatório JSON opcional | `leakage_guard.py` |
| Explicabilidade | SHAP opcional (`--explain`) | código + `shap` em requirements |

### 7.2 Cenários modulares Ax (`run_modular_scenarios.py`)

| Item | Valor | Fonte |
|------|-------|--------|
| Cenários | A1, A3, A5, A6, A9 (ablacao texto / ontologia / contexto / fallback) | `README.md` |
| RF | idem shadow (300 árvores, seed 42) | código |
| TF-IDF | idem shadow | código |
| Validação default | **temporal_holdout** (alternativa: `random_holdout`) | código |
| A6 fallback | thresholds **0.2 / 0.25** no README (exemplo versionado) | `README.md` |

### 7.3 Embeddings Qwen+LoRA + RF + SHAP (`run_lora_embedding_rf_experiment.py`)

| Item | Valor | Fonte |
|------|-------|--------|
| Embeddings | Último **hidden state** Qwen+LoRA, mean pooling mascarado | código |
| `embedding_dim` | **2048** (ex.: overnight full) | `lora_embedding_rf_metrics.json` |
| RF default | `n_estimators=300`, `max_features=sqrt`, `balanced_subsample` | código |
| RF tuned (exemplo) | `n_estimators=500`, etc. | demo metrics JSON |
| Validação | **temporal_holdout** | argparse |
| SHAP | **sim** (`shap` 0.48.0) | requirements + flag `--explain` |
| Fallback RF | `fallback_threshold` (ex.: **0.25** no demo) | metrics JSON |

**sentence-transformers:** não utilizado.

---

## 8. Estudo CPU vs GPU

| Item | Valor | Fonte |
|------|-------|--------|
| Existe? | **Sim**, mas **não** no benchmark CIAP | — |
| Pipeline | Qwen2.5-3B **+ LoRA**, classificação generativa HF | `v2_lite_qwen25_3b_lora_cpu_vs_gpu_metrics.json` |
| Amostra | **316** avaliações (holdout temporal) | idem |
| Qualidade CPU vs GPU | macro-F1 **0,720** vs **0,715** (similar) | idem |
| Latência p50 | CPU **22825 ms** vs GPU **1230 ms** (~18,6×) | idem |
| Latência p95 | CPU **53838 ms** vs GPU **2269 ms** (~23,7×) | idem |
| RAM/VRAM no JSON | **não identificado** | — |
| Implicação shadow | GPU recomendada para interativo; CPU para backlog | `docs/MATRIZ_RESULTADOS_RODADA.md` |

---

## 9. Reprodutibilidade e rastreabilidade

### Seeds / estados aleatórios

| Uso | Seed |
|-----|------|
| Amostra benchmark SLM | **42** |
| LoRA treino | **42** |
| RF / TF-IDF / splits sklearn | **42** |
| Holdout modular (random alternativo) | **42** |

### Datasets / snapshots

| Nome | Caminho típico |
|------|----------------|
| Interno bruto | `data/internal/teleconsultations_internal.csv` |
| Interno (código padrão) | `teleconsultations/internal/teleconsultations_internal.csv` |
| Coorte v2-stable | filtro `registration_datetime >= 2025-01-01` + `build_classification_table` |

### Diretórios de experimentos (principais)

| Experimento | Diretório |
|-------------|-----------|
| Benchmark SLM | `teleconsultations/processed/experiments/slm_benchmark_v2_stable_20260520_162846/` |
| LoRA | `teleconsultations/processed/experiments/v2_latest_slm_lora/` |
| Downstream Qwen base/LoRA | `teleconsultations/processed/experiments/qwen_specialty_downstream_20260520_205908/` |
| Shadow / modular | `teleconsultations/processed/experiments/` (vários `shadow_mode_*`, `modular_scenarios_*`) |

### IDs de caso e hashes

- Benchmark: `case_id` em `sample_120_cases.csv`
- Downstream: `case_id`, `primary_text_hash` (SHA-256 16 chars) em `runs_detailed_*.csv`

### Registro central

- `teleconsultations/processed/experiments/experiment_registry.json` (vários experimentos planejados/executados)

---

## 10. Tabela resumida — parâmetros de inferência

| Experimento | temperature | top_p | top_k / max_tokens | Runs/caso | Backend |
|-------------|-------------|-------|-------------------|-----------|---------|
| Benchmark CIAP | 0.2 | 0.95 | top_k **40**, n_predict **256** | **3** | llama.cpp `/completion` |
| LoRA treino (gen) | 0.2 (config inferência downstream) | 0.95 | max_new **32** (chat) / treino seq **1024** | 1 (eval) | HF generate |
| Downstream especialidade | **0.2** | **0.95** | max_new_tokens **48** | **1** | HF generate |
| Shadow/RF | N/A | N/A | N/A | 1 | RF proba |

---

## 11. Tabela resumida — hiperparâmetros LoRA

| Hiperparâmetro | Valor |
|----------------|-------|
| Método | QLoRA 4-bit NF4 |
| r / alpha / dropout | 16 / 32 / 0.05 |
| target_modules | 7 módulos atenção/FFN |
| learning_rate | 2e-4 |
| epochs | 2 |
| batch × accum | 1 × 16 |
| max_seq_length | 1024 |
| scheduler | cosine, warmup 3% |
| seed | 42 |

---

## 12. Lacunas — informar na dissertação

1. **Versão exata do Python** não está pinada no repositório.
2. **Versões pinadas** de `torch`, `transformers`, `bitsandbytes`, `accelerate`, `datasets` (apenas listagem em `requirements-lora.txt`).
3. **Versão do llama.cpp** (commit/tag da imagem Docker além do nome `server-cuda`).
4. **Sistema operacional e driver NVIDIA/CUDA** não documentados formalmente.
5. **Otimizador** explícito do LoRA (provável AdamW do Trainer).
6. **Contagem exata treino/validação LoRA** no JSON final full (apenas n_eval=316 e logs parciais).
7. **Alinhamento temporal** entre treino LoRA (snapshot completo, pré-2025 incluso) e avaliações v2-stable (>= 2025-01).
8. **CPU vs GPU** ausente no benchmark CIAP; **RAM** não registrada sistematicamente no cpu_vs_gpu JSON.
9. **Binding llama-cpp-python** não usado no benchmark (servidor HTTP separado).
10. **Métricas rigorosas** do benchmark em arquivo separado (`aggregate_summary_rigorous.csv`) — citar ambas as definições na tese.

---

## Referências rápidas de scripts

| Script | Função |
|--------|--------|
| `scripts/run_slm_benchmark_v2_stable.py` | Benchmark CIAP GGUF |
| `scripts/recalc_slm_benchmark_metrics_rigorous.py` | Métricas rigorosas pós-hoc |
| `scripts/run_qwen_specialty_downstream_eval.py` | Qwen base vs +LoRA especialidade |
| `teleconsultations/train_lora_hf.py` | Treino/eval LoRA |
| `teleconsultations/run_shadow_mode_experiment.py` | Shadow RF+TF-IDF |
| `teleconsultations/run_modular_scenarios.py` | Cenários Ax |
| `teleconsultations/run_lora_embedding_rf_experiment.py` | Embeddings+RF+SHAP |

Documentação relacionada: `docs/PROTOCOLO_BENCHMARK_SLM_V2_STABLE.md`, `docs/PROTOCOLO_DOWNSTREAM_ESPECIALIDADE_QWEN.md`, `docs/PROTOCOLO_V2_LITE.md`, `docs/MATRIZ_RESULTADOS_RODADA.md`, `docs/RESUMO_RECALCULO_METRICAS_RIGOROSAS.md`.
