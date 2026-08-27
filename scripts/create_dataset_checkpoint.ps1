param(
    [Parameter(Mandatory = $false)]
    [string]$ServiceAccount,

    [Parameter(Mandatory = $false)]
    [string]$CheckpointName = "",

    [Parameter(Mandatory = $false)]
    [string]$OutputRoot = "data_mart/checkpoints",

    [Parameter(Mandatory = $false)]
    [int]$TrainPerClass = 25,

    [Parameter(Mandatory = $false)]
    [int]$MinClassN = 30,

    [Parameter(Mandatory = $false)]
    [int]$MinLabelCount = 5,

    [Parameter(Mandatory = $false)]
    [int]$RandomState = 42,

    [Parameter(Mandatory = $false)]
    [string]$CohortStart = "2025-01-01",

    [switch]$SkipCollect,
    [switch]$FullRefresh
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

if (-not $CheckpointName) {
    $CheckpointName = Get-Date -Format "yyyyMMdd_HHmmss"
}

$CheckpointRoot = Join-Path $RepoRoot (Join-Path $OutputRoot $CheckpointName)
$SnapshotDir = Join-Path $CheckpointRoot "firestore_snapshot"
$DerivedDir = Join-Path $CheckpointRoot "derived"
$ReportsDir = Join-Path $CheckpointRoot "reports"

if (Test-Path $CheckpointRoot) {
    throw "Checkpoint ja existe: $CheckpointRoot"
}

New-Item -ItemType Directory -Force -Path $SnapshotDir, $DerivedDir, $ReportsDir | Out-Null

$CurrentDataRoot = Join-Path $RepoRoot "data"
foreach ($Layer in @("raw", "internal", "research")) {
    $Source = Join-Path $CurrentDataRoot $Layer
    if (Test-Path $Source) {
        Copy-Item -Path $Source -Destination $SnapshotDir -Recurse
    }
}

foreach ($FileName in @("collection_state.json", "collection_snapshot_manifest.json")) {
    $Source = Join-Path $CurrentDataRoot $FileName
    if (Test-Path $Source) {
        Copy-Item -Path $Source -Destination (Join-Path $SnapshotDir $FileName)
        Copy-Item -Path $Source -Destination (Join-Path $ReportsDir "source_$FileName")
    }
}

$CollectAttempted = -not $SkipCollect
if ($CollectAttempted) {
    if (-not $ServiceAccount) {
        throw "Informe -ServiceAccount 'caminho\serviceAccountKey.json' ou use -SkipCollect."
    }
    if (-not (Test-Path $ServiceAccount)) {
        throw "Service account nao encontrada: $ServiceAccount"
    }

    $CollectArgs = @(
        "teleconsultations/collect_firestore_snapshot.py",
        "--service-account", $ServiceAccount,
        "--base-dir", $SnapshotDir,
        "--state-path", (Join-Path $SnapshotDir "collection_state.json"),
        "--manifest-path", (Join-Path $SnapshotDir "collection_snapshot_manifest.json")
    )
    if ($FullRefresh) {
        $CollectArgs += "--full-refresh"
    }

    python @CollectArgs
}

$SnapshotTeleCsv = Join-Path $SnapshotDir "internal/teleconsultations_internal.csv"
$CompatibleCsv = Join-Path $DerivedDir "teleconsultations_internal_compatible.csv"
if (-not (Test-Path $SnapshotTeleCsv)) {
    throw "CSV de teleconsultas nao encontrado no checkpoint: $SnapshotTeleCsv"
}

python teleconsultations/build_teleconsultations_internal_v2.py `
    --input $SnapshotTeleCsv `
    --output $CompatibleCsv

$CohortOut = Join-Path $DerivedDir "cohort_random_holdout"
python scripts/build_cohort_random_holdout.py `
    --internal-csv $CompatibleCsv `
    --train-per-class $TrainPerClass `
    --min-class-n $MinClassN `
    --min-label-count $MinLabelCount `
    --random-state $RandomState `
    --cohort-start $CohortStart `
    --output-dir $CohortOut

$CheckpointManifest = [ordered]@{
    checkpoint_name = $CheckpointName
    created_at_local = (Get-Date).ToString("o")
    repo_root = $RepoRoot
    collect_attempted = $CollectAttempted
    full_refresh = [bool]$FullRefresh
    skip_collect = [bool]$SkipCollect
    current_data_root_copied_from = $CurrentDataRoot
    firestore_snapshot_dir = $SnapshotDir
    derived_dir = $DerivedDir
    compatible_internal_csv = $CompatibleCsv
    cohort_output_dir = $CohortOut
    cohort_parameters = [ordered]@{
        train_per_class = $TrainPerClass
        min_class_n = $MinClassN
        min_label_count = $MinLabelCount
        random_state = $RandomState
        cohort_start = $CohortStart
    }
    source_manifests = [ordered]@{
        copied_collection_state = (Join-Path $SnapshotDir "collection_state.json")
        copied_or_updated_collection_manifest = (Join-Path $SnapshotDir "collection_snapshot_manifest.json")
    }
}

$CheckpointManifestPath = Join-Path $CheckpointRoot "checkpoint_manifest.json"
$CheckpointManifest | ConvertTo-Json -Depth 8 | Set-Content -Path $CheckpointManifestPath -Encoding UTF8

$SourceCollectionManifest = Join-Path $ReportsDir "source_collection_snapshot_manifest.json"
$FinalCollectionManifest = Join-Path $SnapshotDir "collection_snapshot_manifest.json"
if ((Test-Path $SourceCollectionManifest) -and (Test-Path $FinalCollectionManifest)) {
    $BeforeCollections = @{}
    $BeforeManifest = Get-Content $SourceCollectionManifest -Raw | ConvertFrom-Json
    foreach ($Collection in $BeforeManifest.collections) {
        $BeforeCollections[$Collection.collection] = $Collection
    }

    $AfterManifest = Get-Content $FinalCollectionManifest -Raw | ConvertFrom-Json
    $DeltaRows = foreach ($Collection in $AfterManifest.collections) {
        $Before = $BeforeCollections[$Collection.collection]
        $BeforeN = if ($Before) { [int]$Before.n_raw_after_merge } else { 0 }
        $AfterN = [int]$Collection.n_raw_after_merge
        [pscustomobject]@{
            collection = $Collection.collection
            before_n_raw_after_merge = $BeforeN
            after_n_raw_after_merge = $AfterN
            delta_rows = ($AfterN - $BeforeN)
            fetched = [int]$Collection.n_fetched
            new_or_updated = [int]$Collection.n_new_or_updated
            watermark_field = $Collection.watermark_field
            watermark_value = $Collection.watermark_value
        }
    }

    $DeltaCsv = Join-Path $ReportsDir "checkpoint_delta_summary.csv"
    $DeltaRows | Export-Csv -Path $DeltaCsv -NoTypeInformation -Encoding UTF8
}

$ReadmePath = Join-Path $CheckpointRoot "README.md"
@"
# Dataset checkpoint: $CheckpointName

Este checkpoint foi gerado em area isolada para nao alterar os datasets usados nos experimentos atuais.

## Conteudo

- `firestore_snapshot/`: copia do snapshot atual e, se informado `-ServiceAccount`, snapshot atualizado a partir do Firestore.
- `derived/teleconsultations_internal_compatible.csv`: CSV compativel com os pipelines existentes.
- `derived/cohort_random_holdout/`: coorte e split gerados exclusivamente a partir deste checkpoint.
- `reports/checkpoint_delta_summary.csv`: diferenca entre o snapshot local anterior e o snapshot final do checkpoint, quando disponivel.
- `checkpoint_manifest.json`: metadados do checkpoint e parametros de geracao.

## Observacao de seguranca

Este diretorio pode conter texto clinico e identificadores. Nao publicar nem versionar sem revisao LGPD/CEP.
"@ | Set-Content -Path $ReadmePath -Encoding UTF8

Write-Host "[ok] Checkpoint criado em: $CheckpointRoot"
Write-Host "[ok] Manifesto: $CheckpointManifestPath"
Write-Host "[ok] CSV compativel: $CompatibleCsv"
Write-Host "[ok] Coorte derivada: $CohortOut"
