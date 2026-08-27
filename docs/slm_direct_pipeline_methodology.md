# Pipeline de inferência direta por SLM (classificação de especialidade, sem LoRA)

Relatório metodológico para a dissertação. Documenta **apenas** classificação **direta** de especialidade por Small Language Model **sem adaptação supervisionada (sem LoRA)**. Não altera código nem executa novos experimentos.

**Escopo:** o repositório **não** implementa classificação de especialidade via **GGUF / llama.cpp**; o SLM direto para especialidade usa **Hugging Face Transformers** com `Qwen/Qwen2.5-3B-Instruct`. O benchmark GGUF (`scripts/run_slm_benchmark_v2_stable.py`) trata **extração CIAP-2**, tarefa distinta.

---

## Visão geral: dois runners (HF, sem LoRA)

| Runner | Papel | Script | Artefato principal (base sem LoRA) |
|--------|-------|--------|--------------------------------------|
| **A — Downstream (canônico para comparação com LoRA)** | Prompt com **vocabulário fechado** de especialidades; coorte **v2-stable** | `scripts/run_qwen_specialty_downstream_eval.py` | `qwen_specialty_downstream_20260520_205908/` (`model_id=qwen25_3b_base`) |
| **B — Eval only (referência do projeto)** | Prompt **sem lista** de especialidades no texto; split no **snapshot completo** | `scripts/eval_slm_without_lora.py` → `train_lora_hf._evaluate_generation` | `v2_lite_qwen25_3b_lora_base_no_lora_full_metrics.json` |

A seção **8** e as tabelas executivas em `docs/RESULTADOS_TABELAS_COMPARATIVAS.md` (§8) citam o runner **B** como “SLM sem LoRA” oficial (`v2_lite_best_slm_no_lora_metrics.json`). A rodada **A** é a comparação metodologicamente alinhada ao holdout **v2-stable** e ao mesmo prompt usado na avaliação **base vs +LoRA**.

---

## 1. Modelo utilizado

### Tabela — configuração do modelo

| Item | Valor | Fonte |
|------|-------|--------|
| Nome completo (HF) | **`Qwen/Qwen2.5-3B-Instruct`** | `configs/lora/v2_lite_qwen25_3b.json` → `base_model` |
| Família | Qwen 2.5 Instruct | idem |
| Tamanho | **~3B** parâmetros | convenção do nome do modelo |
| Formato em inferência direta | **Hugging Face** (`AutoModelForCausalLM` + `AutoTokenizer`) | `train_lora_hf._load_model_tokenizer` |
| Formato GGUF (não usado neste pipeline) | `Qwen2.5-3B-Instruct-Q4_K_M.gguf` (referência cruzada ao benchmark CIAP) | `configs/lora/v2_lite_qwen25_3b.json` → `base_model_local_gguf`; `experiment_meta.json` → `gguf_reference_benchmark` |
| Quantização (inferência) | **4-bit NF4** (`BitsAndBytesConfig`, double quant, compute **float16**) | `v2_lite_qwen25_3b.json` → `training`; `_load_model_tokenizer` |
| Backend | **`transformers_generate`** (`model.generate`) | `run_qwen_specialty_downstream_eval.py` → `InferConfig.backend` |
| Dispositivo padrão | **`cuda`** (`device_map="auto"` se 4-bit) | CLI `--device cuda`; métricas: `"device": "cuda"` |
| CPU | Suportada via `--device cpu` (sem 4-bit no mesmo caminho se CUDA indisponível — carrega FP em CPU) | `_load_model_tokenizer` |
| LoRA | **`lora_enabled: false`** — pesos base apenas | `eval_slm_without_lora.py`; ramo `use_lora=False` no downstream |

**VRAM observada (downstream base, 317 casos):** pico máx. **4262 MB** (`aggregate_summary.csv`). Runner B: **device cuda**, p50 latência ~809 ms (`v2_lite_best_slm_no_lora_metrics.json`).

---

## 2. Dataset

### Runner A — downstream (`load_v2_stable_eval_table`)

| Item | Valor | Fonte |
|------|-------|--------|
| Coorte | **v2-stable**: `registration_datetime >= 2025-01-01` | `experiment_meta.json` → `cohort_start_utc` |
| Filtros | `status=completed`, `target_mode=single`, `min_label_count=5`, `normalize_specialties=True`, `split_unspecified_neurology=True` | `load_v2_stable_eval_table` + `build_classification_table` |
| `with_code_dict` | **false** (só `primary_text` na inferência) | `load_v2_stable_eval_table` |
| Variável alvo | **`specialty_label`** | `eval_panel.csv`, `runs_detailed_*.csv` |
| Elegíveis na coorte v2 | **1587** | `training_audit.n_v2_stable_eval_eligible` |
| **Avaliados (teste)** | **317** | `n_eval_test`; `aggregate_summary.csv` |
| Treino (não inferido neste script) | **1270** (v2-stable, 80%) | `training_audit.n_temporal_train_v2` |
| Split | **Holdout temporal** por `registration_datetime`, `test_size=0.2` | `_temporal_split`; `experiment_meta.json` |
| Holdout aleatório | **não** (neste runner) | — |
| Leakage vs treino LoRA | **0** casos de teste no treino reproduzido; `leakage_risk_flag: false` | `experiment_meta.json` → `training_audit` |

### Runner B — `eval_slm_without_lora.py`

| Item | Valor | Fonte |
|------|-------|--------|
| Coorte | Snapshot **completo** via `load_internal()` + `build_classification_table` (**sem** filtro `>= 2025-01-01`) | `eval_slm_without_lora.py` |
| Mesmos filtros de modelagem | `completed`, `min_label_count=5`, `with_code_dict=True` (CIAP extraído mas **não** enviado ao SLM) | idem |
| **Avaliados (teste)** | **316** | `v2_lite_qwen25_3b_lora_base_no_lora_full_metrics.json` → `n_eval` |
| Split | **Holdout temporal** `test_size=0.2` | `_temporal_split` |

---

## 3. Prompt

### Runner A — template com vocabulário fechado (canônico downstream)

**Constante** `PROMPT_TEMPLATE` em `scripts/run_qwen_specialty_downstream_eval.py`:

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

- `{specialty_list}`: lista com prefixo `- ` por linha (`_format_prompt`).
- `{primary_text}`: truncado a **8000** caracteres (`train_lora_hf._cap_clinical_text`).
- **Template final no modelo:** `tokenizer.apply_chat_template` (mensagem `user` única, `add_generation_prompt=True`) quando o tokenizer expõe `chat_template` (Qwen: **sim**). Caso contrário, envia o texto cru do prompt acima (`_format_model_prompt`).

**Vocabulário fechado (19 especialidades na coorte v2-stable):**  
`experiment_meta.json` → `training_audit.specialty_vocab` (Cardiologia, Cirurgia Geral, Dermatologia, …, Reumatologia Pediátrica, Reumatologia adulto).

**Formato esperado da resposta:** uma linha com o **nome exato** de uma especialidade da lista (instrução explícita no prompt).

### Runner B — prompt de avaliação alinhado ao treino LoRA (`_mk_instruction`)

```text
Classifique a solicitacao clinica em uma especialidade medica.
Responda apenas com o nome da especialidade.

Texto clinico:
{text}

Especialidade:
```

- **Sem** enumeração de especialidades no prompt.
- Chat template Qwen: mensagem `user` com o texto acima (`_format_eval_prompt` em `train_lora_hf.py`).
- Sistema extra só para modelos **Phi** (`_SYSTEM_CLASSIFY_PT`); **não** aplicado ao Qwen.

---

## 4. Inferência

### Tabela — parâmetros de inferência

| Parâmetro | Runner A (downstream) | Runner B (`_evaluate_generation`) | Fonte |
|-----------|----------------------|-----------------------------------|--------|
| `temperature` | **0.2** (CLI default) | **0** (greedy: `do_sample=False`) | downstream `argparse`; `train_lora_hf` L321-323 |
| `top_p` | **0.95** | **não aplicado** (sem sampling) | downstream; removido se `do_sample=False` |
| `top_k` | **não identificado** (não passado a `generate`) | idem | — |
| `max_new_tokens` / `n_predict` | **48** (CLI default) | **32** (chat template); **16** sem chat | downstream CLI; `train_lora_hf` L312 |
| `seed` | **não identificado** | **não identificado** | — |
| Stop tokens | `eos_token_id` + extras (`<|end|>`, etc.) via `_eos_token_ids_for_generate` | idem | `train_lora_hf.py` |
| `timeout` | **não identificado** | **não identificado** | — |
| Repetições por caso | **1** (`one_inference_per_case`) | **1** | `experiment_meta.json`; loop único |
| `do_sample` | `temperature > 0` → **True** | **False** | downstream L253; train L323 |
| `repetition_penalty` | **1.12** só se modelo Phi | idem | downstream L263-264 |
| `use_cache` | **True** (Qwen); False em Phi | idem | downstream L258 |
| Normalização saída bruta | `_strip_generation_artifacts` (remove `<|...|>`) | idem | `train_lora_hf.py` |

**Backend:** sempre geração causal HF, **não** API llama.cpp.

---

## 5. Pós-processamento

Função central: **`_extract_label(generated, known_labels)`** (`teleconsultations/train_lora_hf.py`).

| Etapa | Comportamento |
|-------|----------------|
| Limpeza | Remove marcadores de chat; strip de `Especialidade:` |
| Normalização | NFKD, minúsculas, remove acentos combinantes, colapsa espaços (`_norm`) |
| Vocabulário fechado | `known_labels` = conjunto de `specialty_label` do **conjunto de teste** (runner A: 19 classes) |
| Matching | (1) igualdade exata após `_norm`; (2) linhas da saída de trás para frente; (3) `startswith` com rótulos ordenados por comprimento; (4) match parcial só se saída ≤ 48 chars |
| Resposta vazia | **`Sem sugestao`** |
| Sem match | **`Sem sugestao`** (fallback explícito — **não** é threshold de probabilidade) |
| “Alucinação” de rótulo | Rótulo fora de `known_labels` após parse → contado em `hallucinated_label` (downstream); na prática `_extract_label` só devolve labels conhecidos ou `Sem sugestao` |
| Matching aproximado | **Sim**, via normalização Unicode + substring (ver regras acima) |
| Top-k / lista de sugestões | **não** no SLM direto (diferente do RF com `suggest_labels_with_threshold`) |

**Runner A** registra: `y_pred_raw`, `y_pred_normalized`, `valid_label`, `hallucinated_label`, `is_fallback`.

---

## 6. Métricas

### Runner A (`_compute_metrics` + `aggregate_summary.csv`)

| Métrica | Descrição |
|---------|-----------|
| `accuracy` | Acurácia top-1 |
| `macro_f1`, `weighted_f1` | F1 macro e ponderada (`sklearn`, `zero_division=0`) |
| `balanced_accuracy` | Acurácia balanceada |
| `valid_label_rate` | Fração com rótulo no vocabulário |
| `hallucination_label_rate` | Fração marcada como alucinação |
| `fallback_rate` | Fração `Sem sugestao` |
| `latency_ms_mean`, `latency_ms_p50`, `latency_ms_std` | Tempo por caso |
| `ram_mb_peak_mean`, `vram_mb_peak_max` | Memória (amostra por caso) |

**Por classe:** `per_class_metrics_qwen25_3b_base.csv` (derivado de `classification_report`).

**Runner B** (`_evaluate_generation`):

| Métrica | Incluída |
|---------|----------|
| `accuracy`, `macro_f1`, `weighted_f1` | sim |
| `critical_recall_macro` | sim, se `critical_classes` no config (ex.: Cardiologia, Neurologia) |
| `fallback_rate` | sim |
| `latency_p50_ms`, `latency_p95_ms` | sim |
| `balanced_accuracy`, `hallucination_label_rate` | **não** no JSON resumido |

### Resultados versionados (base sem LoRA)

| Runner | Macro-F1 | Accuracy | Fallback | p50 (ms) |
|--------|----------|----------|----------|----------|
| A — downstream v2-stable | **0,350** | **0,514** | **0,035** | **1161** |
| B — eval full snapshot | **0,429** | **0,519** | **0,184** | **809** |

Fontes: `qwen_specialty_downstream_20260520_205908/aggregate_summary.csv`; `v2_lite_best_slm_no_lora_metrics.json`.

### Figuras

**não identificado** — o runner de especialidade **não** gera PNG/PDF; apenas CSV, JSON, LaTeX e Markdown.

---

## 7. Artefatos

### Runner A — `teleconsultations/processed/experiments/qwen_specialty_downstream_<run_id>/`

Exemplo: **`qwen_specialty_downstream_20260520_205908/`**

| Arquivo | Conteúdo |
|---------|----------|
| `experiment_meta.json` | Protocolo, prompt, vocabulário, auditoria, inferência |
| `eval_panel.csv` | Painel de teste (case_id, specialty_label, primary_text hash) |
| `runs_detailed_qwen25_3b_base.csv` | Inferência caso a caso (SLM direto) |
| `aggregate_summary.csv` | Resumo base vs LoRA |
| `per_class_metrics_qwen25_3b_base.csv` | Métricas por especialidade |
| `confusion_matrix_qwen25_3b_base.csv` | Matriz de confusão |
| `tabela_comparativa_base_vs_lora.tex` | Tabela LaTeX |
| `RELATORIO_DOWNSTREAM.md` | Relatório narrativo |

### Runner B — `teleconsultations/processed/experiments/v2_latest_slm_lora/`

| Arquivo | Conteúdo |
|---------|----------|
| `v2_lite_qwen25_3b_lora_base_no_lora_full_metrics.json` | Métricas agregadas |
| `v2_lite_qwen25_3b_lora_base_no_lora_full_predictions.csv` | `y_true`, `y_pred`, `primary_text` |
| `v2_lite_best_slm_no_lora_metrics.json` | Seleção curatorial do “melhor SLM sem LoRA” para tabelas executivas |

### Metadados registrados

`mode`, `experiment_id`, `base_model`, `lora_enabled`, `config_path`, `device`, timestamps (`created_at_utc` no downstream).

---

## 8. Relação com os demais pipelines

```text
primary_text
    ├── TF-IDF + RF (+ CIAP)     → shadow mode / cenários Ax (baseline clássico)
    ├── SLM direto HF (sem LoRA) → este documento (runners A e B)
    ├── SLM + LoRA (HF)          → mesmo downstream, ramo qwen25_3b_lora
    ├── SLM GGUF (llama.cpp)     → benchmark CIAP-2 apenas (não especialidade)
    └── Embeddings LoRA + RF     → run_lora_embedding_rf_experiment.py
```

| Pergunta | Resposta |
|----------|----------|
| Onde o SLM direto aparece? | Comparação **base vs LoRA** (`run_qwen_specialty_downstream_eval.py`); tabela executiva §8 em `RESULTADOS_TABELAS_COMPARATIVAS.md`; seleção em `v2_lite_best_slm_no_lora_metrics.json`. |
| Baseline para LoRA? | **Sim.** O mesmo backbone HF sem adapter é o **controle** antes do `PeftModel.from_pretrained`; LoRA foi treinado com prompt `_mk_instruction` (diferente do prompt downstream com lista fechada). |
| Comparação com RF? | Shadow v2-stable: macro-F1 RF **0,482** vs SLM direto downstream **0,350** (mesma ordem de grandeza de coorte, protocolos diferentes). |
| Comparação com GGUF? | **Não direta** para especialidade: GGUF usado em `run_slm_benchmark_v2_stable.py` para **JSON CIAP**, não para classificar especialidade. |

Documentação relacionada: `docs/PROTOCOLO_DOWNSTREAM_ESPECIALIDADE_QWEN.md`, `docs/CONFIG_LORA_V2_LITE.md` (se existir), `docs/SHORTLIST_V2_SLM.md`, `docs/CURADORIA_SLM.md`.

---

## 9. Fluxo de inferência (texto para dissertação)

Para cada caso do holdout temporal v2-stable, constrói-se o `primary_text` e o prompt de classificação com a lista fechada das 19 especialidades elegíveis. O modelo **Qwen2.5-3B-Instruct** é carregado em **4-bit NF4** via Hugging Face e, para cada registro, gera-se uma continuação curta (`max_new_tokens=48`, amostragem com `temperature=0.2` e `top_p=0.95`) a partir do template de chat. A saída textual passa por limpeza de tokens especiais e pelo extrator `_extract_label`, que normaliza strings e as confronta com o vocabulário do teste; respostas vazias ou não reconhecidas tornam-se **“Sem sugestão”**. As predições são comparadas ao rótulo humano `specialty_label` com acurácia, F1 macro/ponderada, taxa de fallback e latência. Este pipeline **não** aplica LoRA e **não** usa llama.cpp; serve de linha de base generativa para contrastar com o mesmo backbone após adaptação PEFT e com o classificador TF-IDF+RF.

---

## 10. Lacunas e informações não encontradas

1. **Classificação de especialidade via GGUF** — não implementada; só HF para esta tarefa.
2. **`seed` reprodutível** na geração — não fixado nos scripts.
3. **`top_k`** na geração — não configurado.
4. **`timeout`** por requisição HF — não identificado.
5. **Duas configurações de prompt/protocolo** (runners A e B) — não unificadas; dissertação deve declarar qual rodada cita.
6. **Figuras automáticas** do pipeline SLM direto — não geradas.
7. **Versão exata** de `transformers`/`torch` por run — não no JSON (apenas em handoff/docs externos).
8. **`stop` strings customizadas** além de EOS — não identificado.
9. Runner B usa **316** vs **317** casos no runner A — coortes/splits ligeiramente diferentes (v2-stable vs snapshot full).
10. **`eval_protocol.specialty_vocab_closed`** no JSON downstream lista **18** entradas no array serializado vs **19** em `training_audit.specialty_vocab` — verificar consistência ao citar (possível omissão de serialização em uma das listas).

---

## Referência rápida de comandos

```powershell
# Runner A — downstream (base + LoRA; base = SLM direto)
python scripts/run_qwen_specialty_downstream_eval.py --device cuda --only-model base

# Runner B — só base, snapshot completo
python scripts/eval_slm_without_lora.py --config configs/lora/v2_lite_qwen25_3b.json --device cuda
```
