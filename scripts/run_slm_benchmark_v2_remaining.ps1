# Aguarda Qwen 3B fechar e executa os 4 modelos restantes em sequencia.
# Uso: .\scripts\run_slm_benchmark_v2_remaining.ps1

$ErrorActionPreference = "Stop"

function Invoke-DockerCompose {
    param([string[]]$ComposeArgs)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & docker compose -f docker-compose.slm-benchmark.yml @ComposeArgs 2>&1 | Out-Null
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) {
        throw "docker compose falhou (exit $code): $($ComposeArgs -join ' ')"
    }
}
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$env:LLAMA_CPP_IMAGE = "ghcr.io/ggml-org/llama.cpp:server-cuda"

$outDir = Join-Path $RepoRoot "teleconsultations/processed/experiments/slm_benchmark_v2_stable_20260520_162846"
$qwenRaw = Join-Path $outDir "by_model/qwen2.5_3b_q4/raw_outputs"
$qwenDone = Join-Path $outDir "by_model/qwen2.5_3b_q4/runs_detailed.csv"

$profileMap = @{
    "tinyllama_1.1b_q4" = "tinyllama"
    "phi3.5_mini_q4"    = "phi35mini"
    "llama3.2_3b_q4"    = "llama32_3b"
    "qwen2.5_7b_q4"     = "qwen7b"
}

$remaining = @(
    "tinyllama_1.1b_q4",
    "phi3.5_mini_q4",
    "llama3.2_3b_q4",
    "qwen2.5_7b_q4"
)

function Stop-AllBenchmarkContainers {
    Invoke-DockerCompose @(
        "--profile", "tinyllama", "--profile", "qwen3b",
        "--profile", "phi35mini", "--profile", "llama32_3b", "--profile", "qwen7b",
        "down"
    )
}

function Wait-ForQwenCompletion {
    Write-Host "[wait] Aguardando Qwen 3B (360 inferencias ou runs_detailed.csv)..."
    while ($true) {
        if (Test-Path $qwenDone) {
            Write-Host "[ok] Qwen 3B concluido (runs_detailed.csv)."
            return
        }
        $n = 0
        if (Test-Path $qwenRaw) {
            $n = (Get-ChildItem $qwenRaw -Filter "*.json" -ErrorAction SilentlyContinue).Count
        }
        Write-Host "  progresso Qwen: $n/360"
        if ($n -ge 360) {
            # runner ainda pode estar agregando; espera CSV
            Start-Sleep -Seconds 30
            if (Test-Path $qwenDone) { return }
        }
        Start-Sleep -Seconds 60
    }
}

function Wait-ServerHealth([int]$Port) {
    $url = "http://127.0.0.1:$Port/health"
    for ($i = 0; $i -lt 90; $i++) {
        $code = curl.exe -s -o NUL -w "%{http_code}" --max-time 3 $url 2>$null
        if ($code -eq "200") {
            Write-Host "[ok] Servidor em $url"
            return
        }
        Start-Sleep -Seconds 5
    }
    throw "Servidor nao respondeu em $url"
}

if (-not (Test-Path (Join-Path $outDir "sample_120_cases.csv"))) {
    throw "Amostra nao encontrada em $outDir"
}

if (-not (Test-Path $qwenDone)) {
    Wait-ForQwenCompletion
} else {
    Write-Host "[ok] Qwen 3B ja concluido."
}

foreach ($id in $remaining) {
    $modelCsv = Join-Path $outDir "by_model/$id/runs_detailed.csv"
    if (Test-Path $modelCsv) {
        Write-Host "[skip] $id ja concluido."
        continue
    }

    $profile = $profileMap[$id]
    Write-Host "`n=== $id (profile $profile) ==="
    Stop-AllBenchmarkContainers
    Invoke-DockerCompose @("--profile", $profile, "up", "-d")
    $portMap = @{ tinyllama = 8080; phi35mini = 8082; llama32_3b = 8083; qwen7b = 8084 }
    Wait-ServerHealth $portMap[$profile]
    Start-Sleep -Seconds 10

    python scripts/run_slm_benchmark_v2_stable.py --models $id --output-dir $outDir --save-raw
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Falha em $id (exit $LASTEXITCODE)"
        Stop-AllBenchmarkContainers
        exit $LASTEXITCODE
    }
}

Stop-AllBenchmarkContainers
Write-Host "`n[ok] Modelos restantes concluidos. Saida: $outDir"
Write-Host "Metricas parciais: python scripts/_partial_slm_metrics.py --model-id <id>"
