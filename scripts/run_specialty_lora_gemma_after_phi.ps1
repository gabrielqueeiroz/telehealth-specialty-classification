# Aguarda conclusao do Phi full e inicia Gemma (QLoRA especialidade).
param(
    [ValidateSet("smoke", "full")]
    [string]$Mode = "full",

    [int]$PollSeconds = 60,
    [int]$MaxWaitMinutes = 1440
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$phiMetrics = Join-Path $RepoRoot (
    "teleconsultations/processed/experiments/specialty_lora_random_holdout/" +
    "specialty_rh_phi35_mini_lora_${Mode}_metrics.json"
)
$gemmaMetrics = Join-Path $RepoRoot (
    "teleconsultations/processed/experiments/specialty_lora_random_holdout/" +
    "specialty_rh_gemma2_2b_lora_${Mode}_metrics.json"
)

if (Test-Path $gemmaMetrics) {
    Write-Host "[ok] Gemma ja finalizado: $gemmaMetrics"
    exit 0
}

Write-Host "[wait] Aguardando Phi ($Mode): $phiMetrics"
$deadline = (Get-Date).AddMinutes($MaxWaitMinutes)
while (-not (Test-Path $phiMetrics)) {
    if ((Get-Date) -gt $deadline) {
        throw "Timeout aguardando Phi ($MaxWaitMinutes min)."
    }
    Start-Sleep -Seconds $PollSeconds
}

Write-Host "[ok] Phi concluido. Iniciando Gemma ($Mode)..."
& (Join-Path $RepoRoot "scripts/run_specialty_lora_train_suite.ps1") -Mode $Mode -Models gemma
