# Runbook de Execucao v2 LoRA

## Pre-flight (obrigatorio)
- Confirmar dataset polido com split temporal congelado.
- Confirmar acesso GPU/CUDA no ambiente de treino.
- Confirmar espaco em disco >= 50GB livre durante a execucao.

## Configs prontas
- `configs/lora/v2_lite_qwen25_3b.json`
- `configs/lora/v2_lite_phi35_mini.json`

## Ordem de execucao
1. Smoke Qwen LoRA
2. Full Qwen LoRA
3. Smoke Phi LoRA
4. Full Phi LoRA
5. CPU vs GPU no melhor candidato

## Comandos (prontos)
Instalar dependencias (uma vez):

```bash
pip install -r requirements-lora.txt
```

```bash
python teleconsultations/run_v2_lora_experiment.py --config configs/lora/v2_lite_qwen25_3b.json --mode smoke --external-command "python teleconsultations/train_lora_hf.py --config {config} --mode {mode}"
python teleconsultations/run_v2_lora_experiment.py --config configs/lora/v2_lite_qwen25_3b.json --mode full --external-command "python teleconsultations/train_lora_hf.py --config {config} --mode {mode}"
python teleconsultations/run_v2_lora_experiment.py --config configs/lora/v2_lite_phi35_mini.json --mode smoke --external-command "python teleconsultations/train_lora_hf.py --config {config} --mode {mode}"
python teleconsultations/run_v2_lora_experiment.py --config configs/lora/v2_lite_phi35_mini.json --mode full --external-command "python teleconsultations/train_lora_hf.py --config {config} --mode {mode}"
python teleconsultations/run_v2_lora_experiment.py --config configs/lora/v2_lite_qwen25_3b.json --mode cpu_vs_gpu --external-command "python teleconsultations/train_lora_hf.py --config {config} --mode {mode}"
```

## Artefatos esperados
Em `teleconsultations/processed/experiments/v2_latest_slm_lora/`:
- `<experiment_id>_metrics.json`
- `<experiment_id>_predictions.csv`
- `<experiment_id>_training_config.json`
- `<experiment_id>_lora_adapter_metadata.json`

## Critério de aprovação
- `macro_f1` e `critical_recall_macro` do LoRA >= base.
- `fallback_rate` nao piora sem justificativa clinica.
- em CPU vs GPU: qualidade equivalente e ganho de latencia no GPU.
