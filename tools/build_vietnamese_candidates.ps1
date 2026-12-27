param(
    [string]$OutputFile = 'wikipedia_vi_candidates.jsonl'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dataRoot = Join-Path $root 'data\raw\text\vi'
$outputPath = Join-Path $dataRoot $OutputFile
$utf8 = New-Object System.Text.UTF8Encoding($false)

function Get-Sha256([string]$Text) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        return ([BitConverter]::ToString($sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($Text)))).Replace('-', '').ToLowerInvariant()
    } finally { $sha.Dispose() }
}

$files = Get-ChildItem $dataRoot -Recurse -File -Filter '*.jsonl' | Where-Object {
    $_.DirectoryName -ne $dataRoot -and ($_.Name -like 'wikipedia_vi_*.jsonl' -or $_.Name -like 'wikinews_vi_*.jsonl')
}
if ($files.Count -eq 0) { throw 'Không tìm thấy tệp candidate theo từng nguồn/lĩnh vực.' }

$records = New-Object System.Collections.Generic.List[object]
$seenIds = @{}
$seenContent = @{}
$domainCounts = @{}
$sourceCounts = @{}
$licenseCounts = @{}
$duplicatesRemoved = 0
$privacyFlags = 0

foreach ($file in $files) {
    $raw = [IO.File]::ReadAllText($file.FullName, [Text.Encoding]::UTF8)
    foreach ($line in ($raw -split "`r?`n" | Where-Object { $_.Trim() })) {
        $record = $line | ConvertFrom-Json
        if (-not $record.sample_id -or -not $record.source -or -not $record.text) { throw "Thiếu sample_id/source/text trong $($file.FullName)" }
        $record.text = ([regex]::Replace([string]$record.text, '\s+', ' ')).Normalize([Text.NormalizationForm]::FormC).Trim()
        $record.task_type = 'pretraining_text'
        $record.privacy_checked = $false
        $record | Add-Member -NotePropertyName source_license_verified -NotePropertyValue $false -Force
        $record.review.status = 'pending'
        $record.review.reviewer = 'pending'
        $record.review.reviewed_at = $null
        $record.review.factuality_checked = $false
        $record.review.safety_checked = $false
        $record.source.content_sha256 = Get-Sha256 $record.text

        $sampleId = [string]$record.sample_id
        $contentHash = [string]$record.source.content_sha256
        if ($seenIds.ContainsKey($sampleId) -or $seenContent.ContainsKey($contentHash)) {
            $duplicatesRemoved++
            continue
        }
        $seenIds[$sampleId] = $true
        $seenContent[$contentHash] = $true

        $email = [string]$record.text -match '(?i)[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}'
        $phone = [string]$record.text -match '(?<!\d)(?:\+?84|0)(?:3|5|7|8|9)\d{8}(?!\d)'
        $idNumber = [string]$record.text -match '(?<!\d)\d{9}(?:\d{3})?(?!\d)'
        if ($email -or $phone -or $idNumber) {
            $privacyFlags++
            $record.review.notes = 'Cờ rà soát tự động: cần kiểm tra thủ công dấu hiệu email/số điện thoại/số định danh.'
        } else {
            $record.review.notes = 'Chờ người kiểm duyệt kiểm tra độ chính xác, an toàn, quyền riêng tư và giấy phép từng trang.'
        }

        $records.Add($record)
        $domain = [string]$record.domain
        $publisher = [string]$record.source.publisher
        $license = [string]$record.source.license
        if (-not $domainCounts.ContainsKey($domain)) { $domainCounts[$domain] = 0 }
        if (-not $sourceCounts.ContainsKey($publisher)) { $sourceCounts[$publisher] = 0 }
        if (-not $licenseCounts.ContainsKey($license)) { $licenseCounts[$license] = 0 }
        $domainCounts[$domain]++
        $sourceCounts[$publisher]++
        $licenseCounts[$license]++
    }
}

$lines = @($records | ForEach-Object { ConvertTo-Json -InputObject $_ -Depth 16 -Compress })
[IO.File]::WriteAllLines($outputPath, $lines, $utf8)
$registryPath = Join-Path $dataRoot 'source_registry.json'
$manifest = [ordered]@{
    dataset = 'vietnamese_text_candidates'
    language = 'vi'
    source_registry_sha256 = (Get-FileHash $registryPath -Algorithm SHA256).Hash.ToLowerInvariant()
    records_sha256 = (Get-FileHash $outputPath -Algorithm SHA256).Hash.ToLowerInvariant()
    record_count = $records.Count
    domain_counts = $domainCounts
    source_counts = $sourceCounts
    license_counts = $licenseCounts
    duplicates_removed = $duplicatesRemoved
    privacy_regex_flags = $privacyFlags
    status = 'pending_manual_review'
    privacy_checked = $false
    reviewed = $false
    output_file = $OutputFile
    created_at = (Get-Date).ToUniversalTime().ToString('o')
    notes = 'Candidate collection only. Verify each page/revision license, attribution, quotations, PII and factuality. Import and approve manually before export or training.'
}
[IO.File]::WriteAllText((Join-Path $dataRoot ([IO.Path]::GetFileNameWithoutExtension($OutputFile) + '.manifest.json')), (ConvertTo-Json -InputObject $manifest -Depth 12), $utf8)

[pscustomobject]@{
    output = $outputPath
    records = $records.Count
    domains = $domainCounts.Count
    duplicates_removed = $duplicatesRemoved
    privacy_regex_flags = $privacyFlags
    sha256 = $manifest.records_sha256
    status = $manifest.status
} | Format-List
