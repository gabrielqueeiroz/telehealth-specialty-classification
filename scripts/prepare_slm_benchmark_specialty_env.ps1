# Prepara ambiente para benchmark SLM especialidade: modelos, amostras fixas, smoke sample.
# Uso: .\scripts\prepare_slm_benchmark_specialty_env.ps1 [-DownloadAll] [-SkipDockerPull]

param(
    [switch]$DownloadAll,
    [switch]$SkipDockerPull
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Repo
$env:PYTHONPATH = "."

Write-Host "=== 1/4 Verificacoes ==="
docker --version | Out-Host
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    Write-Warning "nvidia-smi nao encontrado; inferencia GPU pode falhar."
} else {
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
}

Write-Host "`n=== 2/4 Modelos GGUF ==="
if ($DownloadAll) {
    & "$Repo\scripts\download_slm_benchmark_models.ps1"
} else {
    & "$Repo\scripts\download_slm_benchmark_models.ps1" -GemmaOnly
}

$required = @(
    "Qwen2.5-3B-Instruct-Q4_K_M.gguf",
    "gemma-2-2b-it-Q4_K_M.gguf"
)
foreach ($f in $required) {
    $p = Join-Path $Repo "models\$f"
    if (-not (Test-Path $p)) {
        throw "Modelo obrigatorio ausente: $p (rode com -DownloadAll se necessario)"
    }
}

Write-Host "`n=== 3/4 Amostras fixas + smoke (5 casos) ==="
python scripts/run_slm_benchmark_specialty.py --prepare-only
python scripts/run_slm_benchmark_specialty.py --prepare-smoke

if (-not $SkipDockerPull) {
    Write-Host "`n=== 4/4 Imagem Docker llama.cpp (CUDA) ==="
    docker compose -f docker-compose.slm-benchmark.yml --profile qwen3b pull
}

Write-Host "`n[ok] Ambiente pronto. Smoke:"
Write-Host "  docker compose -f docker-compose.slm-benchmark.yml --profile qwen3b up -d"
Write-Host "  python scripts/run_slm_benchmark_specialty.py --phase phase1_screening --smoke --models qwen2.5_3b_q4"
