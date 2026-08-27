# Pipeline de adaptação supervisionada via LoRA/QLoRA — metodologia

Relatório para a subseção **“Pipeline baseado em adaptação supervisionada via LoRA”** da dissertação. Documentação por inspeção de código e artefatos versionados — **sem** executar treinos nem alterar scripts.

**Escopo principal:** classificação de **especialidade** com `Qwen/Qwen2.5-3B-Instruct` + **QLoRA** (`teleconsultations/train_lora_hf.py`, `configs/lora/v2_lite_qwen25_3b.json`). O benchmark **GGUF** (`run_slm_benchmark_v2_stable.py`) é tarefa **CIAP-2**, não treino LoRA de especialidade.

**Scripts e configs:** `train_lora_hf.py`, `run_v2_lora_experiment.py`, `eval_slm_without_lora.py`, `scripts/run_qwen_specialty_downstream_eval.py`, `run_lora_embedding_rf_experiment.py`.

**Docs relacionados:** `docs/CONFIG_LORA_V2_LITE.md`, `docs/HANDOFF_V2_LORA_STATUS.md`, `docs/PROTOCOLO_DOWNSTREAM_ESPECIALIDADE_QWEN.md`, `docs/COMPARACAO_SMOKE_VS_FULL_LORA.md`, `docs/slm_direct_pipeline_methodology.md`.

---

## 1. Backbone utilizado

| Item | Valor | Fonte |
|------|-------|--------|
| Nome completo | **`Qwen/Qwen2.5-3B-Instruct`** | `configs/lora/v2_lite_qwen25_3b.json` |
| Família | Qwen 2.5 Instruct | idem |
| Tamanho | **~3B** | convenção do modelo |
| Versão HF | **não identificado** (pin no repo) | — |
| Formato em treino/inferência LoRA | **Hugging Face** + **PEFT** | `train_lora_hf._train_lora` |
| Referência GGUF (não usada no LoRA) | `Qwen2.5-3B-Instruct-Q4_K_M.gguf` | `base_model_local_gguf` no config |
| Quantização (treino e inferência HF) | **QLoRA 4-bit NF4**, double quant, compute **float16** | config + `BitsAndBytesConfig` em `_load_model_tokenizer` |
| PEFT | **LoRA**, `peft_type: LORA`, versão **0.19.1** | `adapter/adapter_config.json` |
| Backend inferência | **`transformers` `model.generate`** | `train_lora_hf._evaluate_generation`; downstream `_run_inference` |
| GPU | **CUDA** (`device_map="auto"` em 4-bit); observado **~5,9 / 6,1 GB VRAM** (RTX 3060) | `HANDOFF_V2_LORA_STATUS.md`; `device: cuda` nas métricas |

### Tabela — configuração do modelo (backbone + adaptador)

| Componente | Especificação |
|------------|---------------|
| Backbone HF | Qwen2.5-3B-Instruct |
| Método de adaptação | QLoRA (4-bit NF4 + LoRA injetado via PEFT) |
| Rank LoRA (r) | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Adapter salvo | `v2_latest_slm_lora/v2_lite_qwen25_3b_lora_full/adapter/` |

---

## 2. Dataset

### Origem e construção

| Item | Valor | Fonte |
|------|-------|--------|
| Arquivo de origem | `load_internal()` → `teleconsultations/internal/teleconsultations_internal.csv` ou `data/internal/...` | `train_lora_hf._train_lora` |
| Nome lógico no config | **`dataset_polido_temporal`** | `v2_lite_qwen25_3b.json` |
| Variável alvo | **`specialty_label`** (`medicalspecialty_first` após `build_classification_table`) | `dataset.py` |
| Filtros | `status=completed`, `target_mode=single`, **`min_label_count=5`** | `train_lora_hf.py` |
| `with_code_dict` no treino | **true** (CIAP extraído, **não** entra no prompt LM) | `_train_lora` |
| Normalização neurology split | **não** no `train_lora_hf` (diferente do downstream) | comparar `build_classification_table` calls |

### Tamanhos (run full Qwen, log versionado)

| Partição | n registros | Fonte |
|----------|------------|--------|
| Treino | **1264** | `v2_lite_qwen25_3b_lora_full_run_record.json` stderr (`Map: 1264/1264`) |
| Teste (holdout pós-treino) | **316** | `v2_lite_qwen25_3b_lora_full_metrics.json` → `n_eval` |
| Total modelagem (treino+teste) | **1580** (1264+316) | inferido |
| Nº especialidades no treino | **não identificado** no JSON de métricas | — |
| Suporte mínimo por classe | **≥ 5** exemplos | `min_label_count=5` |

### Split

| Item | Valor | Fonte |
|------|-------|--------|
| Tipo | **Holdout temporal** por `registration_datetime` | `_temporal_split` |
| `test_size` | **0.2** (20% mais recente = teste) | config `evaluation.test_size` |
| Holdout aleatório no treino | **não** | — |
| Validação separada durante treino HF | **não identificado** (sem `eval_dataset` no `Trainer`) | `Trainer` só com `train_dataset` |

**Nota metodológica:** o treino LoRA usa o **snapshot completo** (inclui registros **antes de 2025-01**). A avaliação downstream v2-stable (§6) recorta `>= 2025-01-01` — ver `experiment_meta.json` em `qwen_specialty_downstream_*`.

---

## 3. Construção do dataset de instruções

### Formato (causal LM, não JSON instruction-tuning separado)

O treino usa **modelagem causal**: sequência completa `text` = prompt + resposta (nome da especialidade), com **máscara de loss** nos tokens do prompt (`labels = -100` no prefixo). Funções: `_build_lm_samples`, `_format_train_sequence`, `tok_fn` em `train_lora_hf.py`.

### Template de treinamento (`_mk_instruction`)

```text
Classifique a solicitacao clinica em uma especialidade medica.
Responda apenas com o nome da especialidade.

Texto clinico:
{primary_text}

Especialidade:
```

- `{primary_text}`: truncado a **8000** caracteres (`_cap_clinical_text`).
- **Saída (rótulo) no treino:** string `specialty_label` concatenada após o prompt (via chat template ou texto plano).

### Exemplo de sequência (conceitual)

| Campo | Conteúdo |
|-------|----------|
| Entrada (user) | Template acima + relato clínico |
| Saída (assistant) | Ex.: `Dermatologia` |
| Loss | Calculada **somente** nos tokens da especialidade (prefixo mascarado com `loss_prefix`) |

**Não há** campos JSON `instruction` / `input` / `output` em arquivo separado — lista de dicts `{"text", "label", "loss_prefix?"}` → `datasets.Dataset`.

---

## 4. Configuração LoRA/QLoRA

### Tabela completa de hiperparâmetros

| Hiperparâmetro | Valor | Definido em |
|----------------|-------|-------------|
| Método | **qlora** | config |
| `lora_r` | **16** | config / `adapter_config.json` |
| `lora_alpha` | **32** | config / adapter |
| `lora_dropout` | **0.05** | config / adapter |
| `target_modules` | 7 módulos atenção/FFN (ver §1) | config |
| `bias` | **none** | config |
| `task_type` | **CAUSAL_LM** | config |
| `learning_rate` | **2e-4** | config |
| `lr_scheduler_type` | **cosine** | config |
| `warmup_ratio` | **0.03** | config |
| `weight_decay` | **0.0** | config |
| `num_train_epochs` | **2** (full) | config |
| `per_device_train_batch_size` | **1** | config |
| `gradient_accumulation_steps` | **16** | config |
| Batch efetivo | **16** (1×16) | inferido |
| `max_seq_length` | **1024** | config |
| `gradient_checkpointing` | **true** | config |
| `fp16` | **true** (se CUDA) | config |
| `seed` | **42** | config |
| `load_in_4bit` | **true** | config |
| `bnb_4bit_quant_type` | **nf4** | config |
| `bnb_4bit_use_double_quant` | **true** | config |
| `bnb_4bit_compute_dtype` | **float16** | config |
| Otimizador | **não identificado** explicitamente (padrão **`Trainer` → AdamW**) | `TrainingArguments` sem `optim` |
| `logging_steps` | **5** | código |
| Checkpoints HF | `save_strategy=epoch`, `save_total_limit=3` | config + `_train_lora` |
| Smoke (modo reduzido) | train ≤96, test ≤40, **1** época, **max_steps=20** | `train_lora_hf.py` L451-455 |

---

## 5. Processo de treinamento

| Componente | Uso |
|------------|-----|
| Framework | **Hugging Face Transformers** `Trainer` |
| PEFT | `LoraConfig` + `get_peft_model` |
| bitsandbytes | Quantização 4-bit em CUDA |
| datasets | `Dataset.from_list` + `.map(tok_fn)` |
| Collator | `DataCollatorForLanguageModeling(mlm=False)` |

### Comando e orquestração

```bash
python teleconsultations/train_lora_hf.py --config configs/lora/v2_lite_qwen25_3b.json --mode full
```

Wrapper opcional: `teleconsultations/run_v2_lora_experiment.py` (registra `*_run_record.json`, stderr/stdout).

### Hardware (observado)

- **GPU:** NVIDIA RTX 3060 **6 GB** (`HANDOFF_V2_LORA_STATUS.md`).
- **Tempo treino full:** ~**9536 s** (~2h39); **158** steps; `train_loss` médio **1,459** (`run_record` stdout).

### Checkpoints gerados

| Artefato | Caminho |
|----------|---------|
| Adapter PEFT (principal) | `teleconsultations/processed/experiments/v2_latest_slm_lora/v2_lite_qwen25_3b_lora_full/adapter/` |
| Checkpoints HF intermediários | `.../v2_lite_qwen25_3b_lora_full/hf_checkpoints/` (por época) |
| Tokenizer | salvo junto ao adapter |
| Metadados | `v2_lite_qwen25_3b_lora_full_lora_adapter_metadata.json` |
| Config cópia | `v2_lite_qwen25_3b_lora_training_config.json` |

---

## 6. Processo de inferência

Há **dois protocolos** de inferência pós-treino no repositório:

### A) Avaliação acoplada ao treino (`_evaluate_generation`)

Usada ao final de `--mode full` e em `eval_slm_without_lora.py` / `--eval-only`.

| Parâmetro | Valor |
|-----------|-------|
| Prompt | Template **treino** (`_mk_instruction` + chat template Qwen) |
| `temperature` | **0** (greedy, `do_sample=False`) |
| `top_p` | não aplicado |
| `max_new_tokens` | **32** (com chat template) / **16** sem |
| Vocabulário fechado no prompt | **não** (lista não é injetada) |
| Parse | `_extract_label` + `known_labels` do holdout |
| Fallback | **`Sem sugestao`** |
| `fallback_rate` (full train eval) | **0.0** | `v2_lite_qwen25_3b_lora_full_metrics.json` |

### B) Avaliação downstream (dissertação: base vs +LoRA)

Script: `scripts/run_qwen_specialty_downstream_eval.py` — carrega adapter com `PeftModel.from_pretrained`.

### Template de inferência (downstream) — vocabulário fechado

```text
Voce e um assistente de apoio a regulacao em telessaude.
Classifique a solicitacao clinica em UMA das especialidades medicas permitidas.
Responda apenas com o nome exato da especialidade.

Especialidades permitidas:
{specialty_list}

Texto clinico:
{primary_text}

Especialidade:
```

| Parâmetro | Valor (default CLI) | Fonte |
|-----------|---------------------|--------|
| `temperature` | **0.2** | `experiment_meta.json` |
| `top_p` | **0.95** | idem |
| `top_k` | **não identificado** | — |
| `max_new_tokens` | **48** | idem |
| `seed` | **não identificado** | — |
| Stop tokens | `eos_token_id` + extras (`_eos_token_ids_for_generate`) | `train_lora_hf.py` |
| Repetições/caso | **1** | `one_inference_per_case` |
| Coorte avaliação | v2-stable, **317** testes | downstream meta |
| Fallback | **`Sem sugestao`** via `_extract_label` | `inference.py` / `train_lora_hf._extract_label` |
| Matching aproximado | **sim** (normalização NFKD, substring, linhas) | `_extract_label` |

**Resultados downstream (+LoRA, run `20260520_205908`):** macro-F1 **0,506**, accuracy **0,694**, fallback **0,013**, p50 **1686 ms** (`aggregate_summary.csv`).

---

## 7. Avaliação

### Métricas (treino full — pós `_evaluate_generation`)

| Métrica | Valor versionado (+LoRA) | Fonte |
|---------|--------------------------|--------|
| `n_eval` | 316 | `v2_lite_qwen25_3b_lora_full_metrics.json` |
| `accuracy` | **0,861** | idem |
| `macro_f1` | **0,776** | idem |
| `weighted_f1` | **0,845** | idem |
| `critical_recall_macro` | **0,938** | idem (`critical_classes`: Cardiologia, Neurologia) |
| `fallback_rate` | **0.0** | idem |
| `latency_p50_ms` / `p95` | **1137** / **2137** | idem |

### Métricas (downstream v2-stable — +LoRA)

Ver `qwen_specialty_downstream_20260520_205908/aggregate_summary.csv`: também `balanced_accuracy`, `valid_label_rate`, `hallucination_label_rate`, VRAM/RAM.

### Arquivos produzidos (treino full)

| Arquivo | Conteúdo |
|---------|----------|
| `v2_lite_qwen25_3b_lora_full_metrics.json` | Métricas agregadas |
| `v2_lite_qwen25_3b_lora_full_predictions.csv` | `y_true`, `y_pred`, `primary_text` |
| `v2_lite_qwen25_3b_lora_full_run_record.json` | Comando, logs, duração |
| `v2_lite_qwen25_3b_lora_full_lora_adapter_metadata.json` | Snapshot do config |

### Downstream (+LoRA)

| Arquivo | Conteúdo |
|---------|----------|
| `runs_detailed_qwen25_3b_lora.csv` | Caso a caso |
| `per_class_metrics_qwen25_3b_lora.csv` | Por especialidade |
| `confusion_matrix_qwen25_3b_lora.csv` | Matriz de confusão |
| `aggregate_summary.csv` | Base vs LoRA |
| `tabela_comparativa_base_vs_lora.tex` | LaTeX |
| `RELATORIO_DOWNSTREAM.md` | Narrativa |

### Figuras

**não identificado** — pipeline LoRA de especialidade não gera PNG/PDF automáticos (apenas CSV/JSON/TeX/MD).

### Modos auxiliares

| Modo | Função |
|------|--------|
| `smoke` | Validação rápida (subconjunto + 1 época) |
| `cpu_vs_gpu` | Latência CPU vs GPU com mesmo adapter (`v2_lite_qwen25_3b_lora_cpu_vs_gpu_metrics.json`) |
| `--eval-only` | Só inferência com adapter existente |

---

## 8. Relação com os demais pipelines

```text
                    ┌─────────────────────┐
  primary_text ────►│ TF-IDF + RF (+CIAP) │──► shadow / Ax (baseline clássico)
                    └─────────────────────┘
                    ┌─────────────────────┐
                    ├──► SLM HF base (sem LoRA)
                    ├──► SLM HF + LoRA  ◄── este documento
                    └──► Embeddings LoRA + RF
                    ┌─────────────────────┐
                    └──► GGUF llama.cpp   │──► só extração CIAP (benchmark)
                        └─────────────────────┘
```

| Comparação | Papel do LoRA |
|------------|----------------|
| **SLM direto (sem LoRA)** | Controle: mesmo backbone HF; LoRA é o incremento supervisionado (`docs/slm_direct_pipeline_methodology.md`). Downstream: macro-F1 **0,350** (base) → **0,506** (+LoRA). |
| **TF-IDF + RF** | Baseline distinto; shadow v2-stable macro-F1 **~0,482** vs LoRA downstream **~0,506** (protocolos diferentes). |
| **Shadow mode** | **Não executa** LoRA; simula RF+limiares. LoRA entra na **matriz comparativa executiva** (§8 `RESULTADOS_TABELAS_COMPARATIVAS.md`), não dentro do runner shadow. |
| **Embeddings + RF** | Reutiliza **mesmo adapter** para extrair hidden states (`run_lora_embedding_rf_experiment.py`) — eixo híbrido separado. |
| **Baseline para LoRA?** | **Sim:** treino parte do Qwen base 4-bit; comparação formal em `run_qwen_specialty_downstream_eval.py` e `eval_slm_without_lora.py`. |

---

## 9. Fluxo resumido do pipeline (texto)

1. Carregar teleconsultas internas e montar tabela com `specialty_label` e `primary_text` (`build_classification_table`).
2. Particionar temporalmente (80% treino / 20% teste) por `registration_datetime`.
3. Construir sequências instruídas (prompt + especialidade) e tokenizar até **1024** tokens, mascarando loss no prompt.
4. Carregar **Qwen2.5-3B-Instruct** em **4-bit**, injetar adaptadores **LoRA** (r=16, α=32) via PEFT.
5. Treinar **2 épocas** com `Trainer` (batch efetivo 16, LR 2e-4, cosine), salvar **adapter** e checkpoints.
6. Avaliar no holdout com geração greedy (`_evaluate_generation`) **ou**, em estudo separado, avaliar em coorte v2-stable com prompt de vocabulário fechado (`run_qwen_specialty_downstream_eval.py`).
7. Parsear saída com `_extract_label`, métricas sklearn, artefatos CSV/JSON (e matriz de confusão no downstream).

---

## 10. Lacunas e informações não encontradas

1. **Número exato de especialidades** no conjunto de treino (full) — não exportado nas métricas.
2. **Otimizador** explícito (assumir AdamW padrão do `Trainer`).
3. **Versões pinadas** de `torch`, `transformers`, `peft`, `bitsandbytes` no momento do full (handoff cita torch 2.11.0+cu128).
4. **Conjunto de validação** durante treino (não há early stopping em val).
5. **Dois prompts** (treino vs downstream) — resultados **não são diretamente comparáveis** sem harmonizar protocolo.
6. **`critical_classes`** no config (`Neurologia`) vs rótulos normalizados (`Neurologia Adulto` / `Pediátrica`) — possível desalinhamento de nome.
7. **Recorte temporal:** treino em snapshot **completo**; melhor desempenho reportado no downstream usa coorte **≥ 2025-01**.
8. **Figuras** automáticas do pipeline LoRA — ausentes.
9. **Phi-3.5-mini** LoRA (config alternativo) — fora do escopo principal Qwen; artefatos em `v2_lite_phi35_mini_lora_*`.
10. Thresholds RF em `evaluation` do config (**0.35/0.25**) aplicam-se ao **shadow/RF**, **não** à decisão generativa LoRA.

---

## Referência rápida de comandos

```bash
# Treino full
python teleconsultations/train_lora_hf.py --config configs/lora/v2_lite_qwen25_3b.json --mode full

# Avaliação downstream base vs LoRA (v2-stable)
python scripts/run_qwen_specialty_downstream_eval.py --device cuda

# Só avaliar adapter existente (holdout do snapshot completo)
python teleconsultations/train_lora_hf.py --config configs/lora/v2_lite_qwen25_3b.json --eval-only --max-eval-samples 316 --device cuda
```
