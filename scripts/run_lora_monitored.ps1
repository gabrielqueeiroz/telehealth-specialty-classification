param(
  [Parameter(Mandatory = $true)]
  [string]$ConfigPath,
  [Parameter(Mandatory = $true)]
  [ValidateSet("smoke", "full", "cpu_vs_gpu")]
  [string]$Mode
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$logsDir = Join-Path $projectRoot "teleconsultations\processed\experiments\v2_latest_slm_lora\logs"
New-Item -ItemType Directory -Force -Path $logsDir | Out-Null

$runId = "{0}_{1}" -f ([System.IO.Path]::GetFileNameWithoutExtension($ConfigPath)), $Mode
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"

$stdoutLog = Join-Path $logsDir "$runId`_$stamp.stdout.log"
$stderrLog = Join-Path $logsDir "$runId`_$stamp.stderr.log"
$metaLog = Join-Path $logsDir "$runId`_$stamp.meta.log"
$telemetryCsv = Join-Path $logsDir "$runId`_$stamp.telemetry.csv"

"timestamp,process_id,cpu_seconds,working_set_mb,gpu_util_percent,gpu_mem_used_mb,gpu_mem_total_mb,gpu_temp_c,gpu_power_w" | Out-File -FilePath $telemetryCsv -Encoding utf8

$externalCmd = "python teleconsultations/train_lora_hf.py --config `"$ConfigPath`" --mode `"$Mode`""
# cpu_vs_gpu nao precisa do orquestrador; executar direto evita problemas de quoting aninhado no Windows.
if ($Mode -eq "cpu_vs_gpu") {
  $cmdArgs = "teleconsultations/train_lora_hf.py --config `"$ConfigPath`" --mode `"$Mode`""
} else {
  $cmdArgs = "teleconsultations/run_v2_lora_experiment.py --config `"$ConfigPath`" --mode `"$Mode`" --external-command `"$externalCmd`""
}

"[$(Get-Date -Format o)] START python $cmdArgs" | Tee-Object -FilePath $metaLog -Append | Out-Null

$proc = Start-Process -FilePath "python" -ArgumentList $cmdArgs -PassThru -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -WorkingDirectory $projectRoot

"[$(Get-Date -Format o)] PID=$($proc.Id)" | Tee-Object -FilePath $metaLog -Append | Out-Null
"Use em outro terminal para acompanhar em tempo real:" | Tee-Object -FilePath $metaLog -Append | Out-Null
"  Get-Content `"$stdoutLog`" -Wait" | Tee-Object -FilePath $metaLog -Append | Out-Null
"  Get-Content `"$stderrLog`" -Wait" | Tee-Object -FilePath $metaLog -Append | Out-Null

while (-not $proc.HasExited) {
  $ts = Get-Date -Format o
  $cpu = ""
  $wsMb = ""
  try {
    $p = Get-Process -Id $proc.Id -ErrorAction Stop
    $cpu = [math]::Round($p.CPU, 2)
    $wsMb = [math]::Round($p.WorkingSet64 / 1MB, 2)
  } catch {}

  $gpuUtil = ""
  $gpuMemUsed = ""
  $gpuMemTotal = ""
  $gpuTemp = ""
  $gpuPower = ""
  try {
    $line = nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    if ($line) {
      $parts = $line.Split(",") | ForEach-Object { $_.Trim() }
      if ($parts.Count -ge 5) {
        $gpuUtil = $parts[0]
        $gpuMemUsed = $parts[1]
        $gpuMemTotal = $parts[2]
        $gpuTemp = $parts[3]
        $gpuPower = $parts[4]
      }
    }
  } catch {}

  "$ts,$($proc.Id),$cpu,$wsMb,$gpuUtil,$gpuMemUsed,$gpuMemTotal,$gpuTemp,$gpuPower" | Out-File -FilePath $telemetryCsv -Append -Encoding utf8
  Start-Sleep -Seconds 10
}

$proc.Refresh()
$exitCode = $proc.ExitCode

"[$(Get-Date -Format o)] END exit_code=$exitCode" | Tee-Object -FilePath $metaLog -Append | Out-Null
"stdout: $stdoutLog" | Tee-Object -FilePath $metaLog -Append | Out-Null
"stderr: $stderrLog" | Tee-Object -FilePath $metaLog -Append | Out-Null
"telemetry: $telemetryCsv" | Tee-Object -FilePath $metaLog -Append | Out-Null

Write-Output "Run finalizado com exit_code=$exitCode"
if ($exitCode -ne 0) {
  exit $exitCode
}
