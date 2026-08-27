# Baixa GGUFs do benchmark SLM para ./models.
# Espelho opcional: -MirrorSlmModels e variavel SLM_MODELS_DIR.
# Uso: .\scripts\download_slm_benchmark_models.ps1 [-GemmaOnly] [-MirrorSlmModels]

param(
    [switch]$GemmaOnly,
    [switch]$MirrorSlmModels
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$ModelsDir = Join-Path $Repo "models"
New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null

function Test-HfCli {
    if (-not (Get-Command hf -ErrorAction SilentlyContinue)) {
        Write-Host "Instalando huggingface_hub (hf CLI)..."
        python -m pip install -q -U "huggingface_hub[cli]"
    }
}

function Get-Gguf {
    param(
        [string]$RepoId,
        [string]$FileName
    )
    $dest = Join-Path $ModelsDir $FileName
    if (Test-Path $dest) {
        $mb = [math]::Round((Get-Item $dest).Length / 1MB, 1)
        Write-Host "[skip] $FileName ja existe ($mb MB)"
        return $dest
    }
    Write-Host "[download] $RepoId -> $FileName"
    hf download $RepoId $FileName --local-dir $ModelsDir
    if (-not (Test-Path $dest)) {
        throw "Download falhou: $dest"
    }
    return $dest
}

Test-HfCli

$all = @(
    @{ Repo = "bartowski/TinyLlama-1.1B-Chat-v1.0-GGUF"; File = "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf" },
    @{ Repo = "Qwen/Qwen2.5-3B-Instruct-GGUF"; File = "Qwen2.5-3B-Instruct-Q4_K_M.gguf" },
    @{ Repo = "bartowski/Phi-3.5-mini-instruct-GGUF"; File = "Phi-3.5-mini-instruct-Q4_K_M.gguf" },
    @{ Repo = "bartowski/Llama-3.2-3B-Instruct-GGUF"; File = "Llama-3.2-3B-Instruct-Q4_K_M.gguf" },
    @{ Repo = "Qwen/Qwen2.5-7B-Instruct-GGUF"; File = "Qwen2.5-7B-Instruct-Q4_K_M.gguf" },
    @{ Repo = "bartowski/Mistral-7B-Instruct-v0.3-GGUF"; File = "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf" },
    @{ Repo = "bartowski/gemma-2-2b-it-GGUF"; File = "gemma-2-2b-it-Q4_K_M.gguf" }
)

$targets = if ($GemmaOnly) {
    $all | Where-Object { $_.File -like "gemma*" }
} else {
    $all
}

foreach ($t in $targets) {
    Get-Gguf -RepoId $t.Repo -FileName $t.File
}

if ($MirrorSlmModels) {
    $mirror = $env:SLM_MODELS_DIR
    if (-not $mirror) {
        Write-Host "[skip] Set SLM_MODELS_DIR to mirror GGUF files outside ./models"
    } elseif (Test-Path $mirror) {
        foreach ($t in $targets) {
            $src = Join-Path $ModelsDir $t.File
            if (Test-Path $src) {
                Copy-Item -Force $src (Join-Path $mirror $t.File)
            }
        }
        Write-Host "[ok] Espelhado em $mirror"
    } else {
        Write-Host "[skip] SLM_MODELS_DIR does not exist: $mirror"
    }
}

Write-Host "`nModelos em $ModelsDir :"
Get-ChildItem $ModelsDir -Filter "*.gguf" | ForEach-Object {
    Write-Host ("  {0,-45} {1,6} MB" -f $_.Name, [math]::Round($_.Length / 1MB, 0))
}
