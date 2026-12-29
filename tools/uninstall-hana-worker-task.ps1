$ErrorActionPreference = 'Stop'
$taskName = 'Hana AI Worker'
$task = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if (-not $task) {
    Write-Host "Scheduled task '$taskName' is not installed."
    exit 0
}
Unregister-ScheduledTask -TaskName $taskName -Confirm:$false
Write-Host "Scheduled task '$taskName' removed. The worker process, if running, is not force-stopped."
