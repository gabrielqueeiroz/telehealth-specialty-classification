# Handoff - Execucao v2 LoRA (estado atual)

## Estado no momento deste handoff
- Execucao ativa:
  - `python teleconsultations/run_v2_lora_experiment.py --config configs/lora/v2_lite_qwen25_3b.json --mode smoke --external-command "python teleconsultations/train_lora_hf.py --config {config} --mode {mode}"`
- Processo Python em GPU observado via `nvidia-smi`.
- Uso de GPU durante execucao:
  - ~98% de utilizacao
  - ~5.9 / 6.1 GB de VRAM

## O que ja foi ajustado
- Dependencias LoRA instaladas (`requirements-lora.txt`).
- PyTorch atualizado para build CUDA (`torch 2.11.0+cu128`).
- Runner LoRA implementado:
  - `teleconsultations/train_lora_hf.py`
  - `teleconsultations/run_v2_lora_experiment.py`
- Configs LoRA prontas:
  - `configs/lora/v2_lite_qwen25_3b.json`
  - `configs/lora/v2_lite_phi35_mini.json`

## Problemas encontrados anteriormente
- quoting incorreto no wrapper monitorado (`run_lora_monitored.ps1`) causando erro de argumentos.
- execucoes duplicadas em paralelo mantendo GPU ocupada.
- fallback para CPU em tentativas antigas (antes do torch CUDA), com erro de memoria virtual.

## Diferenca: execucao direta vs wrapper monitorado
- Direta (atual): mais simples, menos pontos de falha de quoting.
- Wrapper monitorado: adiciona telemetry/log detalhado por timestamp, mas exige montagem correta do comando.

## Artefatos esperados ao concluir smoke
Em `teleconsultations/processed/experiments/v2_latest_slm_lora/`:
- `<experiment_id>_smoke_metrics.json`
- `<experiment_id>_smoke_predictions.csv`
- `<experiment_id>_smoke_lora_adapter_metadata.json`
- `<experiment_id>_smoke_run_record.json`

## Proximos passos apos smoke
1. Validar metricas e status no `run_record`.
2. Executar full do Qwen (noite).
3. Executar smoke/full do Phi.
4. Rodar `cpu_vs_gpu` no melhor candidato.

## Comandos prontos
```bash
python teleconsultations/run_v2_lora_experiment.py --config configs/lora/v2_lite_qwen25_3b.json --mode smoke --external-command "python teleconsultations/train_lora_hf.py --config {config} --mode {mode}"
python teleconsultations/run_v2_lora_experiment.py --config configs/lora/v2_lite_qwen25_3b.json --mode full --external-command "python teleconsultations/train_lora_hf.py --config {config} --mode {mode}"
python teleconsultations/run_v2_lora_experiment.py --config configs/lora/v2_lite_phi35_mini.json --mode smoke --external-command "python teleconsultations/train_lora_hf.py --config {config} --mode {mode}"
python teleconsultations/run_v2_lora_experiment.py --config configs/lora/v2_lite_phi35_mini.json --mode full --external-command "python teleconsultations/train_lora_hf.py --config {config} --mode {mode}"
python teleconsultations/run_v2_lora_experiment.py --config configs/lora/v2_lite_qwen25_3b.json --mode cpu_vs_gpu --external-command "python teleconsultations/train_lora_hf.py --config {config} --mode {mode}"
```
