# Suite benchmark especialidade + demografia (idade/sexo)
#
# Pipelines: TF-IDF+RF, Qwen 7B GGUF, Qwen 3B QLoRA
#
# Uso:
#   .\scripts\run_specialty_demog_benchmark_suite.ps1
#   .\scripts\run_specialty_demog_benchmark_suite.ps1 -SkipLora

param(
    [switch]$SkipLora,
    [switch]$SkipGguf
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RepoRoot

Write-Host ">>> [1/4] Enriquecendo coorte com demografia (patients)..."
python scripts/enrich_cohort_with_demographics.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ">>> [2/4] TF-IDF + RF (texto + CIAP + idade/sexo)..."
python scripts/run_specialty_tfidf_rf_holdout.py `
    --config configs/lora/specialty_random_holdout_demog/tfidf_rf.json `
    --output-dir teleconsultations/processed/experiments/specialty_rf_random_holdout_demog
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not $SkipGguf) {
    Write-Host ">>> [3/4] Qwen 7B base GGUF (primary_text_slm)..."
    $health = try { Invoke-RestMethod -Uri "http://127.0.0.1:8084/health" -TimeoutSec 5 } catch { $null }
    if (-not $health) {
        Write-Host "Subindo servidor Qwen 7B (docker)..."
        docker compose -f docker-compose.slm-benchmark.yml --profile qwen7b up -d
        $deadline = (Get-Date).AddMinutes(8)
        while ((Get-Date) -lt $deadline) {
            Start-Sleep -Seconds 5
            $health = try { Invoke-RestMethod -Uri "http://127.0.0.1:8084/health" -TimeoutSec 5 } catch { $null }
            if ($health) { break }
        }
        if (-not $health) { throw "Servidor Qwen 7B nao respondeu em /health" }
    }
    python scripts/eval_specialty_base_gguf_holdout.py `
        --holdout-config configs/lora/specialty_random_holdout_demog/qwen2.5_7b.json `
        --output-dir teleconsultations/processed/experiments/specialty_base_random_holdout_demog
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host ">>> [3/4] Qwen 7B GGUF ignorado (-SkipGguf)"
}

if (-not $SkipLora) {
    Write-Host ">>> [4/4] Qwen 3B QLoRA (treino + eval, primary_text_slm)..."
    python teleconsultations/train_lora_hf.py `
        --config configs/lora/specialty_random_holdout_demog/qwen2.5_3b.json `
        --mode full
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host ">>> [4/4] Qwen 3B LoRA ignorado (-SkipLora)"
}

Write-Host "[ok] Suite demog concluida."
