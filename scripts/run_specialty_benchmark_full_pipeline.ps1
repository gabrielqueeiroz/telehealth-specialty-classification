# Fila sequencial: Phi LoRA eval -> Gemma LoRA full -> base (3 modelos) -> tabela comparativa.
param(
    [switch]$SkipPhiEval,
    [switch]$SkipGemmaTrain,
    [switch]$SkipBaseEval,
    [switch]$SkipComparisonTable
)

$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $false
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

function Initialize-HfTokenFromFile {
    if ($env:HF_TOKEN -or $env:HUGGING_FACE_HUB_TOKEN) { return $true }
    foreach ($path in @(
            (Join-Path $RepoRoot "coleta/HF-TOKEN.txt"),
            (Join-Path $RepoRoot "docs/HF-TOKEN.txt")
        )) {
        if (-not (Test-Path $path)) { continue }
        $tok = (Get-Content $path -Raw -ErrorAction SilentlyContinue).Trim()
        if ($tok) {
            $env:HF_TOKEN = $tok
            $env:HUGGING_FACE_HUB_TOKEN = $tok
            Write-Host "[ok] HF token carregado de $path"
            return $true
        }
    }
    return $false
}

function Invoke-PythonStep {
    param(
        [string]$Title,
        [string[]]$PythonArgs
    )
    Write-Host "`n=== $Title ===" -ForegroundColor Cyan
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & python @PythonArgs
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) {
        throw "$Title falhou (exit=$code)"
    }
}

Initialize-HfTokenFromFile | Out-Null

$LogDir = Join-Path $RepoRoot "teleconsultations/processed/experiments/specialty_lora_random_holdout/logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$pipeLog = Join-Path $LogDir "pipeline_${stamp}.log"

"=== pipeline specialty_rh $stamp ===" | Tee-Object -FilePath $pipeLog -Append

$phiMetrics = Join-Path $RepoRoot (
    "teleconsultations/processed/experiments/specialty_lora_random_holdout/" +
    "specialty_rh_phi35_mini_lora_full_metrics.json"
)
$phiAdapter = Join-Path $RepoRoot (
    "teleconsultations/processed/experiments/specialty_lora_random_holdout/" +
    "specialty_rh_phi35_mini_lora_full/adapter"
)

if (-not $SkipPhiEval) {
    if (Test-Path $phiMetrics) {
        $m = Get-Content $phiMetrics -Raw | ConvertFrom-Json
        if ($m.fallback_rate -lt 0.99) {
            Write-Host "[skip] Phi LoRA eval ja valida: $phiMetrics"
        }
        else {
            Write-Host "[redo] Phi metrics invalidas (fallback=$($m.fallback_rate)); reavaliando..."
            Remove-Item $phiMetrics -Force -ErrorAction SilentlyContinue
        }
    }
    if (-not (Test-Path $phiMetrics)) {
        Invoke-PythonStep "Phi LoRA eval-only (full)" @(
            "teleconsultations/train_lora_hf.py",
            "--config", "configs/lora/specialty_random_holdout/phi3.5_mini.json",
            "--eval-only",
            "--max-eval-samples", "0",
            "--adapter-dir", $phiAdapter,
            "--device", "cuda"
        )
    }
}

$gemmaMetrics = Join-Path $RepoRoot (
    "teleconsultations/processed/experiments/specialty_lora_random_holdout/" +
    "specialty_rh_gemma2_2b_lora_full_metrics.json"
)
if (-not $SkipGemmaTrain -and -not (Test-Path $gemmaMetrics)) {
    if (-not $env:HF_TOKEN -and -not $env:HUGGING_FACE_HUB_TOKEN) {
        throw "Gemma LoRA requer HF_TOKEN (modelo gated)."
    }
    Invoke-PythonStep "Gemma LoRA full (treino + eval)" @(
        "teleconsultations/train_lora_hf.py",
        "--config", "configs/lora/specialty_random_holdout/gemma2_2b.json",
        "--mode", "full"
    )
}

if (-not $SkipBaseEval) {
    & (Join-Path $RepoRoot "scripts/run_specialty_base_eval_suite.ps1")
    if ($LASTEXITCODE -ne 0) { throw "Suite base eval falhou." }
}

if (-not $SkipComparisonTable) {
    Invoke-PythonStep "Tabela comparativa LoRA vs base" @(
        "scripts/build_specialty_rh_comparison_table.py"
    )
}

Write-Host "`n[ok] Pipeline concluido. Log: $pipeLog" -ForegroundColor Green
