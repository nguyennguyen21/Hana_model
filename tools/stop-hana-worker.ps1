$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$dataDir = Join-Path $root 'data\training'
$lock = Join-Path $dataDir 'worker.lock'
$shutdown = Join-Path $dataDir 'shutdown.request'
if (-not (Test-Path -LiteralPath $lock)) {
    Write-Host 'Hana Worker is not running.'
    exit 0
}
New-Item -ItemType File -Force -Path $shutdown | Out-Null
Write-Host 'Graceful shutdown requested. The active job will finish; queued jobs remain saved.'
$deadline = (Get-Date).AddMinutes(30)
while ((Test-Path -LiteralPath $lock) -and (Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 2
}
if (Test-Path -LiteralPath $lock) {
    throw 'Worker did not stop within 30 minutes. It was not force-killed; inspect logs and heartbeat.'
}
Write-Host 'Hana Worker stopped gracefully.'
