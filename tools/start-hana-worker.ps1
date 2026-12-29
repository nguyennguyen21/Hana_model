$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$dataDir = Join-Path $root 'data\training'
$heartbeat = Join-Path $dataDir 'worker.heartbeat'
$lock = Join-Path $dataDir 'worker.lock'
New-Item -ItemType Directory -Force -Path $dataDir | Out-Null

if (Test-Path -LiteralPath $lock) {
    $age = if (Test-Path -LiteralPath $heartbeat) {
        (Get-Date) - [DateTimeOffset]::FromUnixTimeSeconds([long](Get-Content -Raw -LiteralPath $heartbeat)).LocalDateTime
    } else { [TimeSpan]::MaxValue }
    if ($age.TotalSeconds -le 15) {
        Write-Host "Hana Worker is already online (heartbeat age: $([int]$age.TotalSeconds)s)."
        exit 0
    }
    Write-Warning 'Found a stale worker lock. The worker performs its own safe stale-lock recovery after build.'
}

Push-Location $root
try {
    cargo build --release -p hana-api --bin hana-worker
    if ($LASTEXITCODE -ne 0) { throw "Worker build failed with exit code $LASTEXITCODE" }
} finally { Pop-Location }

$exe = Join-Path $root 'target\release\hana-worker.exe'
if (-not (Test-Path -LiteralPath $exe)) { throw "Worker executable not found: $exe" }
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$stdout = Join-Path $root "logs\hana-worker-$stamp.stdout.log"
$stderr = Join-Path $root "logs\hana-worker-$stamp.stderr.log"
New-Item -ItemType Directory -Force -Path (Split-Path $stdout) | Out-Null
$previousRoot = $env:HANA_ROOT
$env:HANA_ROOT = $root
try {
    $process = Start-Process -FilePath $exe -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
} finally { $env:HANA_ROOT = $previousRoot }
Start-Sleep -Seconds 2
if ($process.HasExited) {
    Get-Content -LiteralPath $stderr -ErrorAction SilentlyContinue
    throw "Hana Worker exited during startup (code $($process.ExitCode)). See $stderr"
}
Write-Host "Hana Worker started. PID=$($process.Id)"
Write-Host "Logs: $stdout ; $stderr"
