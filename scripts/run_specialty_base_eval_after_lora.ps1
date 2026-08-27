# Aguarda conclusao do Gemma LoRA e inicia eval base (sem LoRA) dos 3 modelos.
param(
    [int]$PollSeconds = 60,
    [int]$MaxWaitMinutes = 1440
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$gemmaMetrics = Join-Path $RepoRoot (
    "teleconsultations/processed/experiments/specialty_lora_random_holdout/" +
    "specialty_rh_gemma2_2b_lora_full_metrics.json"
)

Write-Host "[wait] Aguardando Gemma LoRA: $gemmaMetrics"
$deadline = (Get-Date).AddMinutes($MaxWaitMinutes)
while (-not (Test-Path $gemmaMetrics)) {
    if ((Get-Date) -gt $deadline) {
        throw "Timeout aguardando Gemma LoRA ($MaxWaitMinutes min)."
    }
    Start-Sleep -Seconds $PollSeconds
}

Write-Host "[ok] Gemma LoRA concluido. Iniciando eval base (Qwen, Phi, Gemma)..."
& (Join-Path $RepoRoot "scripts/run_specialty_base_eval_suite.ps1")
