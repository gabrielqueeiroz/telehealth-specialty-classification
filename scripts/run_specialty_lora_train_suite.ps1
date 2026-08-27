# Treino QLoRA sequencial — especialidade (random holdout, JSON v3)
param(
    [ValidateSet("smoke", "full")]
    [string]$Mode = "full",

    [ValidateSet("gemma", "qwen", "phi", "all")]
    [string]$Models = "all",

    [string]$LogDir = "teleconsultations/processed/experiments/specialty_lora_random_holdout/logs"
)

$ErrorActionPreference = "Stop"
# Warnings do PyTorch/transformers vão para stderr; não devem abortar a suite.
$PSNativeCommandUseErrorActionPreference = $false
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

function Initialize-HfTokenFromFile {
    if ($env:HF_TOKEN -or $env:HUGGING_FACE_HUB_TOKEN) { return $true }
    $candidates = @(
        (Join-Path $RepoRoot "coleta/HF-TOKEN.txt"),
        (Join-Path $RepoRoot "docs/HF-TOKEN.txt")
    )
    foreach ($path in $candidates) {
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

Initialize-HfTokenFromFile | Out-Null

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$suiteLog = Join-Path $LogDir "suite_${stamp}.log"

$queue = @(
    @{ Name = "qwen2.5_3b"; Config = "configs/lora/specialty_random_holdout/qwen2.5_3b.json" },
    @{ Name = "phi3.5_mini"; Config = "configs/lora/specialty_random_holdout/phi3.5_mini.json" },
    @{ Name = "gemma2_2b"; Config = "configs/lora/specialty_random_holdout/gemma2_2b.json"; RequiresHfGated = $true }
)

if ($Models -ne "all") {
    $queue = $queue | Where-Object { $_.Name -like "*$Models*" }
}

"=== specialty LoRA suite ($Mode) $stamp ===" | Tee-Object -FilePath $suiteLog -Append

foreach ($item in $queue) {
    if ($item.RequiresHfGated -and -not $env:HF_TOKEN -and -not $env:HUGGING_FACE_HUB_TOKEN) {
        Write-Warning "Pulando $($item.Name): modelo gated no HuggingFace (defina HF_TOKEN)."
        ">>> SKIP $($item.Name) (HF_TOKEN ausente)" | Tee-Object -FilePath $suiteLog -Append
        continue
    }
    $modelLog = Join-Path $LogDir "${stamp}_$($item.Name)_$Mode.log"
    Write-Host "`n>>> $($item.Name) ($Mode)" -ForegroundColor Cyan
    ">>> start $($item.Name) $Mode $(Get-Date -Format o)" | Tee-Object -FilePath $suiteLog -Append
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & python teleconsultations/train_lora_hf.py --config $item.Config --mode $Mode 2>&1 |
        Tee-Object -FilePath $modelLog -Append
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    if ($exitCode -ne 0) {
        ">>> FAILED $($item.Name) exit=$exitCode" | Tee-Object -FilePath $suiteLog -Append
        throw "Treino falhou: $($item.Name)"
    }
    ">>> done $($item.Name) $(Get-Date -Format o)" | Tee-Object -FilePath $suiteLog -Append
}

Write-Host "`n[ok] Suite concluida. Log: $suiteLog" -ForegroundColor Green
