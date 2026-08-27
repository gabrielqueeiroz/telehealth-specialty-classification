# Orquestra benchmark SLM v2-stable: sobe um servidor llama.cpp por vez e executa o runner.
# Requer: modelos GGUF em ./models, Docker com GPU, Python com deps do repo.
#
# Uso:
#   .\scripts\run_slm_benchmark_v2_stable_suite.ps1
#   .\scripts\run_slm_benchmark_v2_stable_suite.ps1 -PrepareOnly
#   .\scripts\run_slm_benchmark_v2_stable_suite.ps1 -Models "qwen2.5_3b_q4"

param(
    [switch]$PrepareOnly,
    [string]$Models = "",
    [switch]$SaveRaw
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$profileMap = @{
    "tinyllama_1.1b_q4" = "tinyllama"
    "qwen2.5_3b_q4"     = "qwen3b"
    "phi3.5_mini_q4"    = "phi35mini"
    "llama3.2_3b_q4"    = "llama32_3b"
    "qwen2.5_7b_q4"     = "qwen7b"
}

function Stop-AllBenchmarkContainers {
    docker compose -f docker-compose.slm-benchmark.yml --profile tinyllama --profile qwen3b --profile phi35mini --profile llama32_3b --profile qwen7b down 2>$null
}

if ($PrepareOnly) {
    python scripts/run_slm_benchmark_v2_stable.py --prepare-only
    exit $LASTEXITCODE
}

$config = Get-Content "teleconsultations/slm_benchmark_v2_stable_config.json" -Raw | ConvertFrom-Json
$targetModels = @($config.models)
if ($Models) {
    $filter = $Models.Split(",") | ForEach-Object { $_.Trim() }
    $targetModels = $targetModels | Where-Object { $filter -contains $_.id }
}

$runId = (Get-Date).ToUniversalTime().ToString("yyyyMMdd_HHmmss")
$outDir = Join-Path $RepoRoot "teleconsultations/processed/experiments/slm_benchmark_v2_stable_$runId"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

python scripts/run_slm_benchmark_v2_stable.py --prepare-only --output-dir $outDir
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Run dir: $outDir"

foreach ($m in $targetModels) {
    $id = $m.id
    $profile = $profileMap[$id]
    if (-not $profile) {
        Write-Warning "Sem profile Docker para $id — pulando."
        continue
    }
    Write-Host "`n=== Modelo: $id (profile $profile) ==="
    Stop-AllBenchmarkContainers
    docker compose -f docker-compose.slm-benchmark.yml --profile $profile up -d
    Start-Sleep -Seconds 15

    $pyArgs = @(
        "scripts/run_slm_benchmark_v2_stable.py",
        "--models", $id,
        "--output-dir", $outDir
    )
    if ($SaveRaw) { $pyArgs += "--save-raw" }
    python @pyArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Falha no modelo $id"
        Stop-AllBenchmarkContainers
        exit $LASTEXITCODE
    }
}

Stop-AllBenchmarkContainers
Write-Host "`n[ok] Suite concluida. Verifique diretorios slm_benchmark_v2_stable_* em teleconsultations/processed/experiments/"
