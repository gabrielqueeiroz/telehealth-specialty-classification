# Avaliacao base (sem LoRA) — mesmo protocolo da suite QLoRA especialidade.
# Fila sequencial na GPU: Qwen -> Phi -> Gemma.
param(
    [ValidateSet("qwen", "phi", "gemma", "all")]
    [string]$Models = "all",

    [ValidateSet("cuda", "cpu")]
    [string]$Device = "cuda",

    [int]$MaxEvalSamples = 0,

    [string]$LogDir = "teleconsultations/processed/experiments/specialty_base_random_holdout/logs"
)

$ErrorActionPreference = "Stop"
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
$suiteLog = Join-Path $LogDir "suite_base_${stamp}.log"

$queue = @(
    @{ Name = "qwen2.5_3b"; Config = "configs/lora/specialty_random_holdout/qwen2.5_3b.json"; RequiresHfGated = $false },
    @{ Name = "phi3.5_mini"; Config = "configs/lora/specialty_random_holdout/phi3.5_mini.json"; RequiresHfGated = $false },
    @{ Name = "gemma2_2b"; Config = "configs/lora/specialty_random_holdout/gemma2_2b.json"; RequiresHfGated = $true }
)

if ($Models -ne "all") {
    $queue = $queue | Where-Object { $_.Name -like "*$Models*" }
}

"=== specialty base eval (no LoRA) $stamp ===" | Tee-Object -FilePath $suiteLog -Append

$pyArgs = @(
    "scripts/eval_specialty_base_no_lora.py",
    "--device", $Device
)
if ($MaxEvalSamples -gt 0) {
    $pyArgs += @("--max-eval-samples", "$MaxEvalSamples")
}

foreach ($item in $queue) {
    if ($item.RequiresHfGated -and -not $env:HF_TOKEN -and -not $env:HUGGING_FACE_HUB_TOKEN) {
        Write-Warning "Pulando $($item.Name): modelo gated (HF_TOKEN ausente)."
        ">>> SKIP $($item.Name) (HF_TOKEN ausente)" | Tee-Object -FilePath $suiteLog -Append
        continue
    }
    $modelLog = Join-Path $LogDir "${stamp}_$($item.Name)_base.log"
    Write-Host "`n>>> $($item.Name) base eval" -ForegroundColor Cyan
    ">>> start $($item.Name) $(Get-Date -Format o)" | Tee-Object -FilePath $suiteLog -Append
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & python @pyArgs --config $item.Config 2>&1 | Tee-Object -FilePath $modelLog -Append
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    if ($exitCode -ne 0) {
        ">>> FAILED $($item.Name) exit=$exitCode" | Tee-Object -FilePath $suiteLog -Append
        throw "Eval base falhou: $($item.Name)"
    }
    ">>> done $($item.Name) $(Get-Date -Format o)" | Tee-Object -FilePath $suiteLog -Append
}

Write-Host "`n[ok] Suite base concluida. Log: $suiteLog" -ForegroundColor Green
