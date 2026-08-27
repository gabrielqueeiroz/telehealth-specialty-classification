# Protocolo — Benchmark SLM (coorte v2-stable, extração CIAP-2)

## Objetivo

Selecionar o backbone SLM mais robusto para representação semântica clínica estruturada, com foco em JSON válido, códigos CIAP-2 válidos, baixa alucinação, consistência entre repetições e viabilidade em **RTX 3060 6GB**.

## Coorte e amostra

| Item | Valor |
|------|--------|
| Coorte | **v2-stable**: `registration_datetime >= 2025-01-01`, `status=completed`, `min_label_count=5`, modo `single` |
| Fonte | `data/internal/teleconsultations_internal.csv` (colunas derivadas on-the-fly) |
| Amostra | **120** casos, estratificados por `specialty_label` |
| Seed | `random_state=42` (documentado em `slm_benchmark_v2_stable_config.json`) |
| Tag amostra | `benchmark_v2_stable_stratified` |

Artefatos da amostra (por run, diretório com timestamp):

- `sample_120_cases.csv` — `case_id`, `especialidade`, `primary_text`, `amostra`
- `sample_specialty_distribution.csv` — distribuição amostra vs coorte

## Modelos (Q4_K_M)

| ID | GGUF | Porta |
|----|------|-------|
| `tinyllama_1.1b_q4` | `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` | 8080 |
| `qwen2.5_3b_q4` | `Qwen2.5-3B-Instruct-Q4_K_M.gguf` | 8081 |
| `phi3.5_mini_q4` | `Phi-3.5-mini-instruct-Q4_K_M.gguf` | 8082 |
| `llama3.2_3b_q4` | `Llama-3.2-3B-Instruct-Q4_K_M.gguf` | 8083 |
| `qwen2.5_7b_q4` | `Qwen2.5-7B-Instruct-Q4_K_M.gguf` | 8084 |

## Inferência

- **Backend**: `llama_cpp` endpoint `/completion` (POST independente por run; sem chat multi-turno)
- **Prompt**: template CIAP em `scripts/run_slm_benchmark_v2_stable.py` (`PROMPT_TEMPLATE`)
- **Parâmetros**: `temperature=0.2`, `top_p=0.95`, `top_k=40`, `n_predict=256`, `runs_per_case=3`, `timeout=120s`
- **JSON**: `response_format=json_object` quando suportado
- **Pós-processamento**: `strict_ciap=True` (filtra códigos fora da ontologia CIAP-2)

Validações por modelo:

- 120 `case_id` únicos
- **360** inferências (`120 × 3`)

## Métricas

1. Taxa de JSON válido  
2. Taxa de códigos CIAP válidos (todos os códigos brutos na ontologia e formato `^[A-Z]\d{2}$`)  
3. Alucinação: CID-10-like, formato inválido, código fora da ontologia  
4. Latência: média, p50, desvio padrão, p95  
5. RAM/VRAM: pico por inferência (`psutil`, `nvidia-smi`)  
6. Consistência: Jaccard médio entre pares das 3 runs; taxa de consenso exato  
7. Taxa de falha/timeout  
8. Campo obrigatório `ciap_codes` presente  

## Execução

### 1. Preparar amostra (sem GPU)

```powershell
python scripts/run_slm_benchmark_v2_stable.py --prepare-only
```

### 2. Subir um modelo (Docker)

```powershell
docker compose -f docker-compose.slm-benchmark.yml --profile qwen3b up -d
```

### 3. Rodar um modelo

```powershell
python scripts/run_slm_benchmark_v2_stable.py --models qwen2.5_3b_q4 --save-raw
```

### 4. Suite completa (sequencial)

```powershell
.\scripts\run_slm_benchmark_v2_stable_suite.ps1 -SaveRaw
```

## Saídas (`teleconsultations/processed/experiments/slm_benchmark_v2_stable_<UTC>/`)

| Arquivo | Descrição |
|---------|-----------|
| `benchmark_meta.json` | Metadados completos |
| `sample_120_cases.csv` | Painel fixo |
| `aggregate_summary.csv` | Uma linha por modelo |
| `by_model/<id>/runs_detailed.csv` | Uma linha por inferência |
| `by_model/<id>/consistency_by_case.csv` | Jaccard e consenso por caso |
| `tabela_resumo_benchmark.tex` | Tabela LaTeX |
| `figures/*.png` | JSON válido, alucinação, consistência, latência |
| `RESUMO_BENCHMARK.md` | Resumo textual e trade-offs |

Benchmarks anteriores **não são sobrescritos** (novo diretório por timestamp).

## Hardware de referência

- CPU: Ryzen 7 5800H  
- GPU: NVIDIA RTX 3060 6GB  
- RAM: 16 GB  

Registrado em `benchmark_meta.json` → `hardware_reference`.
