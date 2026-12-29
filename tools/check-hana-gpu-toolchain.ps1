param(
    [string]$OutputPath = "reports/language/experiments/gpu_toolchain_audit_20261229.json"
)

$ErrorActionPreference = "Stop"

$nvidiaSmi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
$nvcc = Get-Command nvcc.exe -ErrorAction SilentlyContinue
$cl = Get-Command cl.exe -ErrorAction SilentlyContinue
$rustc = Get-Command rustc.exe -ErrorAction SilentlyContinue
$rustup = Get-Command rustup.exe -ErrorAction SilentlyContinue
$vswherePath = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vswhereFound = Test-Path -LiteralPath $vswherePath
$cudaPath = $env:CUDA_PATH
$cudaRoots = @()
if ($cudaPath) { $cudaRoots += $cudaPath }
$cudaRoots += "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
$cudaInstallations = @()
foreach ($root in $cudaRoots | Select-Object -Unique) {
    if (Test-Path -LiteralPath $root -PathType Container) {
        $cudaInstallations += Get-ChildItem -LiteralPath $root -Directory | ForEach-Object { $_.FullName }
    }
}

$nvidiaSmiOutput = $null
if ($nvidiaSmi) {
    $nvidiaSmiOutput = (& $nvidiaSmi.Source --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1 | Out-String).Trim()
}
$rustHost = $null
if ($rustc) {
    $rustHostLine = & $rustc.Source -vV | Where-Object { $_ -match '^host:' } | Select-Object -First 1
    if ($rustHostLine) { $rustHost = ($rustHostLine -split ':', 2)[1].Trim() }
}
$vswhereOutput = $null
if ($vswhereFound) {
    $vswhereOutput = (& $vswherePath -products '*' -format json 2>&1 | Out-String).Trim()
}

$cudaDriverDll = Test-Path -LiteralPath "$env:WINDIR\System32\nvcuda.dll"
$cudaRuntimeDlls = @()
foreach ($name in @("cudart64_12.dll", "cudart64_120.dll", "cudart64_13.dll")) {
    if (Test-Path -LiteralPath "$env:WINDIR\System32\$name") { $cudaRuntimeDlls += $name }
}

$cudaReady = ($null -ne $nvcc) -and $cudaDriverDll -and $cudaInstallations.Count -gt 0
$report = [ordered]@{
    audit_id = "gpu_toolchain_audit_20261229"
    generated_at_utc = [DateTime]::UtcNow.ToString("o")
    nvidia_smi_found = ($null -ne $nvidiaSmi)
    nvidia_smi_gpu_summary = $nvidiaSmiOutput
    cuda_driver_api_dll_found = $cudaDriverDll
    nvcc_found = ($null -ne $nvcc)
    nvcc_path = if ($nvcc) { $nvcc.Source } else { $null }
    cuda_path = $cudaPath
    cuda_installation_directories = $cudaInstallations
    cuda_runtime_dlls_in_system32 = $cudaRuntimeDlls
    visual_cpp_compiler_found_in_current_path = ($null -ne $cl)
    visual_studio_vswhere_found = $vswhereFound
    visual_studio_installations = $vswhereOutput
    rustc_found = ($null -ne $rustc)
    rustup_found = ($null -ne $rustup)
    rust_target_host = $rustHost
    cuda_toolchain_ready = $cudaReady
    training_gpu_compute_verified = $false
    conclusion = "NVIDIA driver visibility alone does not prove CUDA toolkit or GPU training availability. Run a real device tensor and training smoke test after installing the toolchain."
    note = "Read-only environment probe; does not install packages, modify PATH, or run model training."
}

$parent = Split-Path -Parent $OutputPath
if ($parent) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
$json = $report | ConvertTo-Json -Depth 8
[System.IO.File]::WriteAllText((Join-Path (Get-Location) $OutputPath), $json + [Environment]::NewLine, [System.Text.UTF8Encoding]::new($false))
$report | ConvertTo-Json -Depth 8
