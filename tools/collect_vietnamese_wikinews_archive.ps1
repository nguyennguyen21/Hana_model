param([ValidateRange(1, 20)][int]$MaxPages = 5)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$folder = Join-Path $root 'data\raw\text\vi\news'
$api = 'https://incubator.wikimedia.org/w/api.php'
$license = 'CC-BY-SA-4.0'
$licenseUrl = 'https://creativecommons.org/licenses/by-sa/4.0/'
$userAgent = 'HanaVietnameseCorpusCollector/1.0 (research; contact project maintainer)'

function Invoke-IncubatorApi([hashtable]$Query) {
    $pairs = foreach ($key in $Query.Keys) {
        '{0}={1}' -f [uri]::EscapeDataString([string]$key), [uri]::EscapeDataString([string]$Query[$key])
    }
    $request = [System.Net.HttpWebRequest]::Create($api + '?' + ($pairs -join '&'))
    $request.UserAgent = $userAgent
    $request.Timeout = 45000
    $response = $request.GetResponse()
    try {
        $reader = New-Object System.IO.StreamReader($response.GetResponseStream(), [System.Text.Encoding]::UTF8)
        try { $json = $reader.ReadToEnd() } finally { $reader.Dispose() }
    } finally { $response.Dispose() }
    return ConvertFrom-Json -InputObject $json
}

function Get-Sha256([string]$Text) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        return ([BitConverter]::ToString($sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($Text)))).Replace('-', '').ToLowerInvariant()
    } finally { $sha.Dispose() }
}

if (-not (Test-Path -LiteralPath $folder)) { throw "Không tìm thấy thư mục news: $folder" }
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$list = Invoke-IncubatorApi @{
    action='query'; list='allpages'; apprefix='Wn/vi/'; apnamespace='0'; aplimit='100'; format='json'; utf8='1'
}
$candidates = @($list.query.allpages | Where-Object {
    $_.pageid -and $_.title -like 'Wn/vi/*' -and
    $_.title -notmatch '^Wn/vi/(Bình luận:|Chủ đề:|Thảo luận:|Trang Chính$|Wikinews$)'
})

$records = New-Object System.Collections.Generic.List[object]
$accessed = (Get-Date).ToUniversalTime().ToString('yyyy-MM-dd')
$scanned = 0
foreach ($candidate in $candidates) {
    if ($records.Count -ge $MaxPages) { break }
    $result = Invoke-IncubatorApi @{
        action='query'; pageids=[string]$candidate.pageid; prop='extracts|info|revisions'; explaintext='1'; exsectionformat='plain';
        exchars='30000'; inprop='url'; rvprop='ids|timestamp'; rvslots='main'; format='json'; utf8='1'
    }
    $page = $result.query.pages.PSObject.Properties.Value | Select-Object -First 1
    $scanned++
    Start-Sleep -Seconds 3
    if (-not $page.pageid -or -not $page.fullurl) { continue }
    $text = ([regex]::Replace([string]$page.extract, '\s+', ' ')).Normalize([Text.NormalizationForm]::FormC).Trim()
    if ($text.Length -lt 100) { continue }
    $revision = $page.revisions | Select-Object -First 1
    $pageId = [string]$page.pageid
    $records.Add([ordered]@{
        sample_id = "viwikinews-$pageId"
        language = 'vi'
        domain = 'news'
        task_type = 'pretraining_text'
        difficulty = 'intermediate'
        tags = @('wikinews', 'historical-news')
        source = @{
            title = [string]$page.title
            publisher = 'Wikimedia Incubator Wikinews contributors'
            url = [string]$page.fullurl
            license = $license
            license_url = $licenseUrl
            accessed_at = $accessed
            content_sha256 = (Get-Sha256 $text)
            revision_id = [string]$revision.revid
            revision_timestamp = [string]$revision.timestamp
            attribution = "Wikinews contributors, '$($page.title)', revision $($revision.revid), $($page.fullurl)"
            notes = "Vietnamese Wikinews historical archive; project is read-only from 2026-05-04. Wn/vi is an Incubator test wiki: the Incubator manual states that test-wiki pages use CC BY-SA 4.0, while Wikinews projects commonly use CC BY 2.5. Verify the individual page footer, revision and any license exception, plus third-party quotations, before approval. Revision ID: $($revision.revid); timestamp: $($revision.timestamp)."
        }
        review = @{
            status = 'pending'
            reviewer = 'pending'
            reviewed_at = $null
            notes = 'Tin lưu trữ; cần kiểm tra tính lịch sử, độ chính xác, nội dung trích dẫn, quyền riêng tư và giấy phép từng trang.'
            factuality_checked = $false
            safety_checked = $false
        }
        privacy_checked = $false
        source_license_verified = $false
        split_group = "wikinews-vi-page-$pageId"
        text = $text
    })
}

if ($records.Count -eq 0) { throw 'Không tìm thấy bài Wn/vi nào đủ nội dung để tạo candidate.' }
$utf8 = New-Object System.Text.UTF8Encoding($false)
$file = Join-Path $folder 'wikinews_vi_news.jsonl'
$lines = @($records | ForEach-Object { ConvertTo-Json -InputObject $_ -Depth 16 -Compress })
[IO.File]::WriteAllLines($file, $lines, $utf8)
$manifest = [ordered]@{
    source_id = 'wikinews-vi-archive'
    domain = 'news'
    publisher = 'Wikimedia Incubator Wikinews contributors'
    license = $license
    license_url = $licenseUrl
    license_evidence_url = 'https://incubator.wikimedia.org/wiki/Wn/vi'
    closure_notice_url = 'https://meta.wikimedia.org/wiki/Wikinews'
    accessed_at = (Get-Date).ToUniversalTime().ToString('o')
    record_count = $records.Count
    scanned_pages = $scanned
    output_file = [IO.Path]::GetFileName($file)
    output_sha256 = (Get-FileHash $file -Algorithm SHA256).Hash.ToLowerInvariant()
    status = 'pending_manual_review_historical_archive'
    warning = 'Read-only historical archive, not current news. Verify each page footer, attribution, external quotes and privacy before approval.'
}
[IO.File]::WriteAllText((Join-Path $folder 'wikinews_vi_news.manifest.json'), (ConvertTo-Json -InputObject $manifest -Depth 10), $utf8)
[pscustomobject]@{ domain='news'; records=$records.Count; status=$manifest.status; output=$file } | Format-List
