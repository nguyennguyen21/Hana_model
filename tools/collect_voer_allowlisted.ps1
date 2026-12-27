param(
    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string[]]$QueueIds,
    [string]$Reviewer
)

# This collector deliberately accepts queue IDs, never arbitrary URLs. A page
# is fetched only after a human has recorded item-level rights clearance in
# voer_review_queue.json. It never imports or approves corpus records.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dataRoot = Join-Path $root 'data\raw\text\vi'
$queuePath = Join-Path $dataRoot 'voer_review_queue.json'
$queue = Get-Content -LiteralPath $queuePath -Raw -Encoding UTF8 | ConvertFrom-Json
$utf8 = New-Object System.Text.UTF8Encoding($false)

function Get-Sha256Bytes([byte[]]$Bytes) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try { return ([BitConverter]::ToString($sha.ComputeHash($Bytes))).Replace('-', '').ToLowerInvariant() }
    finally { $sha.Dispose() }
}

function Get-MetaContent([string]$Html, [string]$Name) {
    $escaped = [regex]::Escape($Name)
    $patterns = @(
        '<meta\s+[^>]*(?:name|property)=["'']' + $escaped + '["''][^>]*content=["'']([^"'']*)["''][^>]*>',
        '<meta\s+[^>]*content=["'']([^"'']*)["''][^>]*(?:name|property)=["'']' + $escaped + '["''][^>]*>'
    )
    foreach ($pattern in $patterns) {
        $match = [regex]::Match($Html, $pattern, [Text.RegularExpressions.RegexOptions]::IgnoreCase)
        if ($match.Success) { return [System.Net.WebUtility]::HtmlDecode($match.Groups[1].Value).Trim() }
    }
    return ''
}

function Convert-HtmlToText([string]$Html) {
    $content = [regex]::Match($Html, '(?is)<(main|article)[^>]*>(.*?)</\1>')
    if ($content.Success) { $body = $content.Groups[2].Value }
    else {
        $bodyMatch = [regex]::Match($Html, '(?is)<body[^>]*>(.*?)</body>')
        if (-not $bodyMatch.Success) { throw 'Could not find an HTML body to extract.' }
        $body = $bodyMatch.Groups[1].Value
    }
    $body = [regex]::Replace($body, '(?is)<(script|style|noscript|svg|nav|footer|header)[^>]*>.*?</\1>', ' ')
    $body = [regex]::Replace($body, '(?i)<br\s*/?>|</(p|div|li|h[1-6]|tr|section|article)>', "`n")
    $body = [regex]::Replace($body, '<[^>]+>', ' ')
    $body = [System.Net.WebUtility]::HtmlDecode($body)
    $lines = $body -split "`r?`n" | ForEach-Object { [regex]::Replace($_, '\s+', ' ').Trim() } | Where-Object { $_ }
    return (($lines -join "`n").Normalize([Text.NormalizationForm]::FormC)).Trim()
}

if (-not $Reviewer -or $Reviewer.Trim().Length -lt 2) {
    throw 'Provide -Reviewer to identify the person responsible for collection-rights review.'
}
$selected = @()
foreach ($queueId in ($QueueIds | Select-Object -Unique)) {
    $item = @($queue.records | Where-Object { $_.queue_id -eq $queueId }) | Select-Object -First 1
    if (-not $item) { throw "Queue ID is not in the allowlist: $queueId" }
    if ($item.collection_authorized -ne $true -or $item.rights_review_status -ne 'cleared_for_collection') {
        throw "Refusing to fetch '$queueId': manual cleared_for_collection review is missing. Do not infer rights from the host default license."
    }
    if (-not $item.rights_reviewer -or -not $item.rights_reviewed_at -or -not $item.rights_evidence_url) {
        throw "Refusing to fetch '$queueId': reviewer, review timestamp or rights evidence URL is missing."
    }
    $uri = [Uri]$item.url
    if ($uri.Scheme -ne 'https' -or $uri.Host -ne 'voer.edu.vn') { throw "URL outside the host allowlist: $($item.url)" }
    $selected += $item
}

$outputDir = Join-Path $dataRoot 'voer'
$rawDir = Join-Path $outputDir 'raw'
New-Item -ItemType Directory -Force -Path $rawDir | Out-Null
$records = New-Object System.Collections.Generic.List[object]
$runItems = New-Object System.Collections.Generic.List[object]

foreach ($item in $selected) {
    Write-Host "Fetching rights-reviewed item: $($item.queue_id)"
    $response = Invoke-WebRequest -Uri $item.url -Method Get -UseBasicParsing -TimeoutSec 45 -Headers @{
        'User-Agent' = 'HanaVietnameseCorpusCollector/1.0 (research; item-level permission reviewed)'
        'Accept' = 'text/html,application/xhtml+xml'
    }
    if ([string]$response.StatusCode -ne '200') { throw "Unexpected HTTP status for $($item.queue_id): $($response.StatusCode)" }
    $html = [string]$response.Content
    if ($html.Length -gt 8MB) { throw "Page exceeds the 8 MiB limit: $($item.queue_id)" }
    $htmlBytes = [Text.Encoding]::UTF8.GetBytes($html)
    $htmlHash = Get-Sha256Bytes $htmlBytes
    $text = Convert-HtmlToText $html
    if ($text.Length -lt 500) { throw "Extracted content is too short; inspect manually: $($item.queue_id)" }

    $rawPath = Join-Path $rawDir ($item.queue_id + '.html')
    if (Test-Path -LiteralPath $rawPath) { throw "Refusing to overwrite existing raw HTML: $rawPath" }
    [IO.File]::WriteAllBytes($rawPath, $htmlBytes)
    $textHash = Get-Sha256Bytes ([Text.Encoding]::UTF8.GetBytes($text))
    $pageTitle = Get-MetaContent $html 'og:title'
    if (-not $pageTitle) { $pageTitle = [string]$item.title }
    $author = Get-MetaContent $html 'author'
    if (-not $author) { $author = [string]$item.author }
    $accessedAt = (Get-Date).ToUniversalTime().ToString('yyyy-MM-dd')
    $sampleId = 'voercand-' + ($item.queue_id -replace '[^A-Za-z0-9._-]', '-')

    $records.Add([ordered]@{
        sample_id = $sampleId
        language = 'vi'
        domain = [string]$item.domain_proposal
        task_type = 'pretraining_text'
        difficulty = 'intermediate'
        tags = @('voer', 'candidate', [string]$item.domain_proposal)
        source = @{
            title = $pageTitle
            publisher = 'Vietnam Foundation / VOER contributors'
            url = [string]$item.url
            license = 'CC-BY-3.0'
            license_url = 'https://creativecommons.org/licenses/by/3.0/'
            accessed_at = $accessedAt
            content_sha256 = $textHash
            attribution = if ($author) { "$author, '$pageTitle', VOER, $($item.url)" } else { "VOER contributors, '$pageTitle', $($item.url); author attribution requires reviewer confirmation" }
            notes = "Queue ID=$($item.queue_id); rights reviewer=$($item.rights_reviewer); rights reviewed at=$($item.rights_reviewed_at); rights evidence=$($item.rights_evidence_url); raw HTML SHA-256=$htmlHash; raw file=$([IO.Path]::GetFileName($rawPath)); page-level revision metadata not exposed by this collector."
        }
        review = @{
            status = 'pending'
            reviewer = 'pending'
            reviewed_at = $null
            notes = 'Candidate collected after collection-rights review; third-party content, author attribution, PII, factuality and safety still require separate review.'
            factuality_checked = $false
            safety_checked = $false
        }
        privacy_checked = $false
        source_license_verified = $false
        split_group = "voer-item-$($item.queue_id)"
        text = $text
    })
    $runItems.Add([ordered]@{
        queue_id = $item.queue_id
        url = $item.url
        raw_html_file = [IO.Path]::GetFileName($rawPath)
        raw_html_sha256 = $htmlHash
        extracted_text_sha256 = $textHash
        extracted_characters = $text.Length
        author_metadata = $author
        title_metadata = $pageTitle
        fetched_at = (Get-Date).ToUniversalTime().ToString('o')
        status = 'collected_pending_content_review'
    })
    Start-Sleep -Seconds 5
}

$jsonlPath = Join-Path $outputDir 'voer_candidates.jsonl'
if (Test-Path -LiteralPath $jsonlPath) { throw "Refusing to overwrite existing candidate JSONL: $jsonlPath" }
$jsonlLines = @($records | ForEach-Object { ConvertTo-Json -InputObject $_ -Depth 16 -Compress })
[IO.File]::WriteAllLines($jsonlPath, $jsonlLines, $utf8)
$manifest = [ordered]@{
    dataset = 'voer_vietnamese_candidates'
    source_policy_url = [string]$queue.source_policy_url
    default_license = 'CC-BY-3.0'
    collection_reviewer = $Reviewer.Trim()
    collected_at = (Get-Date).ToUniversalTime().ToString('o')
    record_count = $records.Count
    status = 'pending_manual_content_review_not_approved'
    records_file = [IO.Path]::GetFileName($jsonlPath)
    records_sha256 = (Get-FileHash -LiteralPath $jsonlPath -Algorithm SHA256).Hash.ToLowerInvariant()
    items = @($runItems)
    warnings = @(
        'Collection authorization is not the same as final training approval.',
        'All records remain pending; source_license_verified and privacy_checked are false.',
        'HTML extraction is heuristic. Review extracted text against the preserved raw HTML.',
        'Third-party quotations, figures, tables, author attribution and item-specific exceptions require separate human review.',
        'No revision identifier was inferred when the page did not expose one.'
    )
}
$manifestPath = Join-Path $outputDir 'voer_candidates.manifest.json'
if (Test-Path -LiteralPath $manifestPath) { throw "Refusing to overwrite existing manifest: $manifestPath" }
[IO.File]::WriteAllText($manifestPath, (ConvertTo-Json -InputObject $manifest -Depth 16), $utf8)

[pscustomobject]@{ output = $jsonlPath; records = $records.Count; status = $manifest.status; sha256 = $manifest.records_sha256 } | Format-List
