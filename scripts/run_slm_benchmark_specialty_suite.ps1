# Suite benchmark SLM especialidade — um modelo Docker por vez.
# Uso:
#   .\scripts\run_slm_benchmark_specialty_suite.ps1 -Phase phase1_screening [-SkipOptional]
#   .\scripts\run_slm_benchmark_specialty_suite.ps1 -Phase phase2_deep_dive
# Log automatico em runs/<phase>/suite_<timestamp>.log

param(
    [switch]$SaveRaw,
    [switch]$SkipOptional,
    [string]$Phase = "phase1_screening",
    [string]$Models = "",
    # Retoma apos este model_id (ex.: qwen2.5_3b_q4 pula modelos anteriores).
    [string]$StartAfterModel = ""
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Repo

$env:PYTHONPATH = "."

$logDir = Join-Path $Repo "teleconsultations\processed\experiments\slm_benchmark_specialty\runs\$Phase"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir ("suite_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmmss"))
Start-Transcript -Path $logFile -Append | Out-Null
Write-Host "Log da suite: $logFile"

try {
    Write-Host "Preparando amostras fixas..."
    python scripts/run_slm_benchmark_specialty.py --prepare-only

    $allProfiles = @(
        @{ Profile = "tinyllama"; Model = "tinyllama_1.1b_q4" },
        @{ Profile = "qwen3b"; Model = "qwen2.5_3b_q4" },
        @{ Profile = "phi35mini"; Model = "phi3.5_mini_q4" },
        @{ Profile = "llama32_3b"; Model = "llama3.2_3b_q4" },
        @{ Profile = "gemma2b"; Model = "gemma2_2b_q4" },
        @{ Profile = "qwen7b"; Model = "qwen2.5_7b_q4"; Optional = $true },
        @{ Profile = "mistral7b"; Model = "mistral_7b_q4"; Optional = $true }
    )

    if (-not [string]::IsNullOrWhiteSpace($Models)) {
        $wanted = @($Models -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ })
        $profiles = @($allProfiles | Where-Object { $wanted -contains $_.Model })
        if ($profiles.Count -eq 0) {
            throw "Nenhum profile encontrado para Models=$Models"
        }
    } elseif ($Phase -eq "phase2_deep_dive") {
        $profiles = @(
            @{ Profile = "qwen7b"; Model = "qwen2.5_7b_q4" },
            @{ Profile = "gemma2b"; Model = "gemma2_2b_q4" },
            @{ Profile = "qwen3b"; Model = "qwen2.5_3b_q4" },
            @{ Profile = "phi35mini"; Model = "phi3.5_mini_q4" }
        )
    } else {
        $profiles = $allProfiles
    }

    $pastResume = [string]::IsNullOrWhiteSpace($StartAfterModel)
    foreach ($item in $profiles) {
        if (-not $pastResume) {
            if ($item.Model -eq $StartAfterModel) {
                $pastResume = $true
                Write-Host "Retomando apos: $($item.Model)"
                continue
            }
            Write-Host "Pulando (ja concluido): $($item.Model)"
            continue
        }
        if ($SkipOptional -and $item.Optional) {
            Write-Host "Pulando opcional: $($item.Model)"
            continue
        }
        Write-Host "`n=== $($item.Model) ==="
        docker compose -f docker-compose.slm-benchmark.yml --profile $($item.Profile) up -d
        Start-Sleep -Seconds 45

        $pyArgs = @(
            "scripts/run_slm_benchmark_specialty.py",
            "--phase", $Phase,
            "--models", $item.Model
        )
        if ($SaveRaw) { $pyArgs += "--save-raw" }

        python @pyArgs
        if ($LASTEXITCODE -ne 0) {
            throw "Python exit code $LASTEXITCODE para modelo $($item.Model)"
        }

        docker compose -f docker-compose.slm-benchmark.yml --profile $($item.Profile) down
    }

    Write-Host "`nConcluido. Ver teleconsultations/processed/experiments/slm_benchmark_specialty/runs/$Phase/"
}
finally {
    Stop-Transcript | Out-Null
}
