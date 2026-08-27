param(
    [switch]$FullRefresh,
    [switch]$SkipAnalytics,
    [string[]]$Datasets = @()
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

# Carrega .env se existir (sem imprimir senha)
$EnvFile = Join-Path $RepoRoot ".env"
if (Test-Path $EnvFile) {
    Get-Content $EnvFile | ForEach-Object {
        if ($_ -match '^\s*#' -or $_ -match '^\s*$') { return }
        $parts = $_.Split('=', 2)
        if ($parts.Length -eq 2) {
            [System.Environment]::SetEnvironmentVariable($parts[0].Trim(), $parts[1].Trim(), "Process")
        }
    }
}

$argsList = @("teleconsultations/collect_postgres_snapshot.py")
if ($FullRefresh) { $argsList += "--full-refresh" }
if ($SkipAnalytics) { $argsList += "--skip-analytics" }
if ($Datasets.Count -gt 0) {
    $argsList += "--datasets"
    $argsList += $Datasets
}

Write-Host "[pg] coletando segunda base -> data_pg/ (Firestore em data/ permanece intacto)"
python @argsList
if ($LASTEXITCODE -ne 0) {
    throw "Coleta PostgreSQL falhou com exit code $LASTEXITCODE"
}
Write-Host "[ok] ver data_pg/analytics/latest para a assessoria tecnica"
