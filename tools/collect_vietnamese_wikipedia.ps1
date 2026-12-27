param(
    [ValidateRange(1, 20)][int]$MaxPagesPerDomain = 2,
    [string[]]$Domains = @(
        'education', 'technology', 'science_engineering', 'mathematics', 'business',
        'law_society', 'health', 'communication_creativity', 'general', 'entertainment'
    )
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dataRoot = Join-Path $root 'data\raw\text\vi'
$license = 'CC-BY-SA-4.0'
$licenseUrl = 'https://creativecommons.org/licenses/by-sa/4.0/'
$api = 'https://vi.wikipedia.org/w/api.php'
$userAgent = 'HanaVietnameseCorpusCollector/1.0 (research; contact project maintainer)'
$queries = @{
    education = 'incategory:"Giáo dục"'
    technology = 'incategory:"Công nghệ"'
    science_engineering = 'incategory:"Khoa học"'
    mathematics = 'incategory:"Toán học"'
    business = 'incategory:"Kinh tế"'
    law_society = 'pháp luật Việt Nam'
    health = 'incategory:"Y học"'
    communication_creativity = 'incategory:"Ngôn ngữ"'
    general = 'tri thức phổ thông'
    entertainment = 'điện ảnh âm nhạc nghệ thuật'
}

function Get-Sha256([string]$Text) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($Text)
        return ([BitConverter]::ToString($sha.ComputeHash($bytes))).Replace('-', '').ToLowerInvariant()
    } finally { $sha.Dispose() }
}

function Invoke-WikiApi([hashtable]$Query) {
    $pairs = foreach ($key in $Query.Keys) {
        '{0}={1}' -f [uri]::EscapeDataString([string]$key), [uri]::EscapeDataString([string]$Query[$key])
    }
    $uri = $api + '?' + ($pairs -join '&')
    for ($attempt = 1; $attempt -le 4; $attempt++) {
        try {
            $request = [System.Net.HttpWebRequest]::Create($uri)
            $request.UserAgent = $userAgent
            $request.Timeout = 45000
            $request.ReadWriteTimeout = 45000
            $response = $request.GetResponse()
            try {
                $reader = New-Object System.IO.StreamReader($response.GetResponseStream(), [System.Text.Encoding]::UTF8)
                try { $json = $reader.ReadToEnd() } finally { $reader.Dispose() }
            } finally { $response.Dispose() }
            return ConvertFrom-Json -InputObject $json
        } catch {
            if ($attempt -eq 4) { throw }
            Start-Sleep -Seconds (10 * $attempt)
        }
    }
}

$utf8 = New-Object System.Text.UTF8Encoding($false)
$accessed = (Get-Date).ToUniversalTime().ToString('yyyy-MM-dd')
$summary = @()

foreach ($domain in $Domains) {
    if (-not $queries.ContainsKey($domain)) {
        Write-Warning "Bỏ qua domain chưa có query nguồn đã xác định: $domain"
        continue
    }
    $folder = Join-Path $dataRoot $domain
    if (-not (Test-Path -LiteralPath $folder)) {
        throw "Không tìm thấy thư mục domain: $folder"
    }

    Write-Host "Đang tìm trang Wikipedia tiếng Việt cho: $domain"
    try {
    $search = Invoke-WikiApi @{ action='query'; list='search'; srsearch=$queries[$domain]; srnamespace='0'; srlimit=[string]$MaxPagesPerDomain; format='json'; utf8='1' }
    Start-Sleep -Seconds 8
    $pages = @($search.query.search | Where-Object { $_.pageid -and $_.title })
    if ($pages.Count -eq 0) {
        $summary += [pscustomobject]@{ domain=$domain; records=0; status='no_search_results'; file=$null }
        continue
    }

    $pageIds = ($pages | ForEach-Object { [string]$_.pageid }) -join '|'
    $detail = Invoke-WikiApi @{ action='query'; pageids=$pageIds; prop='extracts|info|revisions'; exintro='0'; explaintext='1'; exsectionformat='plain'; exchars='30000'; inprop='url'; rvprop='ids|timestamp'; rvslots='main'; format='json'; utf8='1' }
    Start-Sleep -Seconds 8

    $records = New-Object System.Collections.Generic.List[object]
    foreach ($page in $detail.query.pages.PSObject.Properties.Value) {
        $text = [string]$page.extract
        $text = [regex]::Replace($text, '\s+', ' ').Trim().Normalize([Text.NormalizationForm]::FormC)
        if ($text.Length -lt 300) { continue }
        $revision = $page.revisions | Select-Object -First 1
        $pageId = [string]$page.pageid
        $contentHash = Get-Sha256 $text
        $records.Add([ordered]@{
            sample_id = "viwiki-$pageId"
            language = 'vi'
            domain = $domain
            task_type = 'pretraining_text'
            difficulty = 'intermediate'
            tags = @('wikipedia', $domain)
            source = @{
                title = [string]$page.title
                publisher = 'Wikipedia tiếng Việt contributors'
                url = [string]$page.fullurl
                license = $license
                license_url = $licenseUrl
                accessed_at = $accessed
                content_sha256 = $contentHash
                revision_id = [string]$revision.revid
                revision_timestamp = [string]$revision.timestamp
                attribution = "Wikipedia contributors, '$($page.title)', revision $($revision.revid), $($page.fullurl)"
                notes = "MediaWiki API pageid=$pageId; revision_id=$($revision.revid); revision_timestamp=$($revision.timestamp). Host default license must be confirmed against the page and its revision history before approval."
            }
            review = @{
                status = 'pending'
                reviewer = 'pending'
                reviewed_at = $null
                notes = 'Chờ kiểm tra ngoại lệ bản quyền, chất lượng, độ chính xác, an toàn và quyền sử dụng.'
                factuality_checked = $false
                safety_checked = $false
            }
            privacy_checked = $false
            source_license_verified = $false
            split_group = "wikipedia-vi-page-$pageId"
            text = $text
        })
    }

    $file = Join-Path $folder "wikipedia_vi_$domain.jsonl"
    $lines = @($records | ForEach-Object { ConvertTo-Json -InputObject $_ -Depth 12 -Compress })
    [System.IO.File]::WriteAllLines($file, $lines, $utf8)
    $manifest = [ordered]@{
        source_id = 'vi-wikipedia'
        domain = $domain
        search_query = $queries[$domain]
        api = $api
        license = $license
        license_url = $licenseUrl
        license_evidence_url = 'https://en.wikipedia.org/wiki/Vietnamese_Wikipedia'
        accessed_at = (Get-Date).ToUniversalTime().ToString('o')
        record_count = $records.Count
        status = 'pending_manual_review'
        output_file = [IO.Path]::GetFileName($file)
        output_sha256 = (Get-FileHash $file -Algorithm SHA256).Hash.ToLowerInvariant()
        warning = 'Không tự động duyệt. Kiểm tra license từng trang, nội dung trích dẫn, PII và độ chính xác trước khi import/export.'
    }
    $manifestPath = Join-Path $folder "wikipedia_vi_$domain.manifest.json"
    [System.IO.File]::WriteAllText($manifestPath, (ConvertTo-Json -InputObject $manifest -Depth 8), $utf8)
    $summary += [pscustomobject]@{ domain=$domain; records=$records.Count; status='pending_manual_review'; file=$file }
    Write-Host "  Đã lưu $($records.Count) bản ghi chờ duyệt: $file"
    } catch {
        Write-Warning "Tạm bỏ qua $domain do API lỗi/giới hạn truy cập: $($_.Exception.Message)"
        $summary += [pscustomobject]@{ domain=$domain; records=0; status='api_error_or_rate_limited'; file=$null }
        Start-Sleep -Seconds 20
    }
}

$summary | Format-Table -AutoSize
Write-Host 'Không thu thập tự động news/other: news cần giấy phép rõ ràng từ nhà xuất bản; other là nhãn phân loại, không phải nguồn dữ liệu.'
Write-Host 'Tất cả bản ghi đều pending; chưa được phép huấn luyện cho đến khi kiểm tra nguồn và duyệt trong Corpus Manager.'
