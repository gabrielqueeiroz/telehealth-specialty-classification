# Benchmark SLM — classificação de especialidade

Experimento isolado nesta branch (`experiment/slm-benchmark-especialidade`). Não misturar com `slm_benchmark_v2_stable_*` (tarefa CIAP-2).

## Estrutura de diretórios

```
slm_benchmark_specialty/
├── README.md                    ← este arquivo
├── fixed_samples/               ← vocabulário e distribuições; CSVs com primary_text não entram no snapshot público
│   ├── vocabulario_19_especialidades.json
│   ├── phase1_screening/
│   │   ├── sample_120_specialty.csv   ← privado (texto clínico)
│   │   └── sample_specialty_distribution.csv
│   └── phase2_deep_dive/
│       ├── sample_50_specialty.csv
│       └── sample_specialty_distribution.csv
└── runs/                        ← saídas por execução (runs pesados no .gitignore)
    ├── phase1_screening/<run_id>/
    │   ├── benchmark_meta.json
    │   ├── aggregate_summary.csv
    │   ├── samples/             ← cópia da amostra usada
    │   ├── by_model/<model_id>/
    │   │   ├── runs_detailed.csv
    │   │   ├── consistency_by_case.csv
    │   │   └── raw_outputs/     ← opcional (--save-raw)
    │   ├── tabela_resumo_benchmark.tex
    │   └── RESUMO_BENCHMARK.md
    └── phase2_deep_dive/<run_id>/
        └── … (+ confusion_matrix.csv por modelo)
```

## Fases

| Fase | Casos | Runs/caso | Temperatura | Objetivo |
|------|------:|----------:|------------:|----------|
| `phase1_screening` | 120 | 5 | 0.2 | Triagem: valid_specialty, alucinação, consistência, latência/VRAM |
| `phase2_deep_dive` | 50 | 10 | 0.7 | Dois finalistas: acurácia, F1, matriz de confusão |

**Resumo consolidado da Fase 1:** [`PHASE1_TRIAGEM_INICIAL.md`](PHASE1_TRIAGEM_INICIAL.md) · CSV: [`phase1_aggregate_all_models.csv`](phase1_aggregate_all_models.csv)  
**Resumo consolidado da Fase 2:** [`PHASE2_DEEP_DIVE.md`](PHASE2_DEEP_DIVE.md) · CSV: [`phase2_aggregate_all_models.csv`](phase2_aggregate_all_models.csv)

## Prompt (v2) — conteúdo único + envelope nativo

| Termo | O que é |
|-------|---------|
| **Conteúdo** | `system` (regras + 19 especialidades) + `user` (`primary_text`) — igual para todos |
| **Envelope (wrapper)** | Chat template do GGUF, aplicado pelo llama.cpp em `/v1/chat/completions` |
| **Código** | `teleconsultations/slm_benchmark_specialty_prompt.py` |

Ablação legada: `--prompt-version specialty_plain_v1` → `/completion` sem envelope.

## Preparar ambiente

```powershell
.\scripts\prepare_slm_benchmark_specialty_env.ps1
```

Baixa **Gemma-2-2B-IT Q4_K_M** (~1,7 GB), regenera amostras fixas e painel smoke (5 casos).

## Smoke (validar artefatos)

```powershell
docker compose -f docker-compose.slm-benchmark.yml --profile qwen3b up -d
python scripts/run_slm_benchmark_specialty.py --phase phase1_screening --smoke --models qwen2.5_3b_q4
```

Saida em `runs/phase1_screening/smoke_<timestamp>/`.

## Comandos (producao)

```powershell
python scripts/run_slm_benchmark_specialty.py --prepare-only

docker compose -f docker-compose.slm-benchmark.yml --profile qwen3b up -d
python scripts/run_slm_benchmark_specialty.py --phase phase1_screening --models qwen2.5_3b_q4

docker compose -f docker-compose.slm-benchmark.yml --profile gemma2b up -d
python scripts/run_slm_benchmark_specialty.py --phase phase1_screening --models gemma2_2b_q4

docker compose -f docker-compose.slm-benchmark.yml --profile mistral7b up -d
python scripts/run_slm_benchmark_specialty.py --phase phase1_screening --models mistral_7b_q4

python scripts/run_slm_benchmark_specialty.py --phase phase2_deep_dive --models qwen2.5_3b_q4,phi3.5_mini_q4
```

Config: `teleconsultations/slm_benchmark_specialty_config.json`  
Protocolo: `docs/PROTOCOLO_BENCHMARK_SLM_ESPECIALIDADE.md`

## Vocabulário

19 especialidades (rótulo canônico **Reumatologia Adulto**). Ver `fixed_samples/vocabulario_19_especialidades.json`.
