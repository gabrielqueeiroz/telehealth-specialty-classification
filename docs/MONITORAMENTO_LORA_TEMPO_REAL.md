# Monitoramento LoRA em Tempo Real

## Objetivo
Detectar exatamente **quando** e **como** a execucao encerra (erro silencioso, OOM, timeout, crash de driver, etc.).

## Comando recomendado (PowerShell)
Executar o runner monitorado:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_lora_monitored.ps1 -ConfigPath "configs/lora/specialty_random_holdout/qwen2.5_3b.json" -Mode "smoke"
```

## O que este runner gera
Em `teleconsultations/processed/experiments/specialty_lora_random_holdout/logs/`:
- `*.stdout.log`: saida padrao do processo
- `*.stderr.log`: erros com stacktrace
- `*.meta.log`: inicio/fim, PID, exit_code e caminhos dos logs
- `*.telemetry.csv`: timestamp a cada 10s com:
  - uso de GPU
  - VRAM usada/total
  - temperatura/potencia
  - CPU e memoria do processo Python

## Como acompanhar em tempo real
Em outro terminal:

```powershell
Get-Content "teleconsultations/processed/experiments/v2_latest_slm_lora/logs/<arquivo>.stdout.log" -Wait
Get-Content "teleconsultations/processed/experiments/v2_latest_slm_lora/logs/<arquivo>.stderr.log" -Wait
```

## Interpretação rápida
- `exit_code != 0` + stacktrace -> erro de aplicacao/dependencia.
- `exit_code` anomalo sem stacktrace + queda abrupta em telemetry -> possivel crash externo (driver/OS/OOM).
- VRAM perto de limite + falha repentina -> reduzir batch/seq_len no smoke.
