# Pipeline: coleta Firestore -> sync internal -> auditoria -> split random holdout
param(
    [Parameter(Mandatory = $false)]
    [string]$ServiceAccount,

    [int]$TrainPerClass = 25,
    [int]$MinClassN = 30,
    [int]$RandomState = 42,
    [string]$CohortStart = "2025-01-01",
    [switch]$SkipCollect
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

if (-not $SkipCollect) {
    if (-not $ServiceAccount) {
        Write-Error "Informe -ServiceAccount 'caminho\serviceAccountKey.json' ou use -SkipCollect."
    }
    if (-not (Test-Path $ServiceAccount)) {
        Write-Error "Service account nao encontrada: $ServiceAccount"
    }
    python teleconsultations/collect_firestore_snapshot.py --service-account $ServiceAccount
}

python teleconsultations/build_teleconsultations_internal_v2.py `
    --input "data/internal/teleconsultations_internal.csv" `
    --output "teleconsultations/internal/teleconsultations_internal.csv"

python scripts/analyze_cohort_cap30_eligibility.py `
    --train-per-class $TrainPerClass `
    --min-class-n $MinClassN `
    --cohort-start $CohortStart

python scripts/build_cohort_random_holdout.py `
    --train-per-class $TrainPerClass `
    --min-class-n $MinClassN `
    --random-state $RandomState `
    --cohort-start $CohortStart

Write-Host "[ok] Pipeline de coorte concluido."
