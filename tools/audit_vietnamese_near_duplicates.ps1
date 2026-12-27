param(
    [string]$InputFile = 'data\raw\text\vi\wikipedia_vi_candidates.jsonl',
    [double]$Threshold = 0.82,
    [int]$ShingleSize = 5,
    [string]$OutputFile = 'data\raw\text\vi\near_duplicate_audit.json'
)

# Read-only audit: it reports candidate pairs and never edits/removes records.
$ErrorActionPreference = 'Stop'
if ($Threshold -le 0 -or $Threshold -gt 1) { throw 'Threshold must be in (0, 1].' }
if ($ShingleSize -lt 2 -or $ShingleSize -gt 20) { throw 'ShingleSize must be between 2 and 20.' }
$root = Split-Path -Parent $PSScriptRoot
$inputPath = Join-Path $root $InputFile
$outputPath = Join-Path $root $OutputFile
if (-not (Test-Path -LiteralPath $inputPath)) { throw "JSONL not found: $inputPath" }

function Get-Shingles([string]$Text, [int]$Size) {
    $normalized = $Text.Normalize([Text.NormalizationForm]::FormC).ToLowerInvariant()
    $normalized = [regex]::Replace($normalized, '[^\p{L}\p{N}]+', ' ')
    $tokens = @($normalized.Split(' ', [StringSplitOptions]::RemoveEmptyEntries))
    $set = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    if ($tokens.Count -lt $Size) {
        if ($tokens.Count -gt 0) { [void]$set.Add(($tokens -join ' ')) }
        return ,$set
    }
    for ($i = 0; $i -le $tokens.Count - $Size; $i++) {
        [void]$set.Add(($tokens[$i..($i + $Size - 1)] -join ' '))
    }
    return ,$set
}

$records = New-Object System.Collections.Generic.List[object]
$lineNumber = 0
foreach ($line in [IO.File]::ReadLines($inputPath, [Text.Encoding]::UTF8)) {
    $lineNumber++
    if (-not $line.Trim()) { continue }
    try { $record = $line | ConvertFrom-Json }
    catch { throw "Invalid JSON at line $lineNumber : $($_.Exception.Message)" }
    $text = if ($record.text) { [string]$record.text } elseif ($record.response) { [string]$record.response } else { '' }
    if (-not $text -and $record.messages) { $text = (($record.messages | ForEach-Object { [string]$_.content }) -join ' ') }
    if (-not $text -and $record.instruction) { $text = [string]$record.instruction + ' ' + [string]$record.input }
    if (-not $text) { continue }
    $records.Add([pscustomobject]@{
        sample_id = [string]$record.sample_id
        source_url = [string]$record.source.url
        domain = [string]$record.domain
        shingles = (Get-Shingles $text $ShingleSize)
    })
}

$pairs = New-Object System.Collections.Generic.List[object]
for ($i = 0; $i -lt $records.Count; $i++) {
    for ($j = $i + 1; $j -lt $records.Count; $j++) {
        $left = $records[$i].shingles
        $right = $records[$j].shingles
        if ($left.Count -eq 0 -or $right.Count -eq 0) { continue }
        $intersection = 0
        foreach ($shingle in $left) { if ($right.Contains($shingle)) { $intersection++ } }
        $union = $left.Count + $right.Count - $intersection
        if ($union -eq 0) { continue }
        $similarity = $intersection / $union
        if ($similarity -ge $Threshold) {
            $pairs.Add([ordered]@{
                left_sample_id = $records[$i].sample_id
                right_sample_id = $records[$j].sample_id
                left_source_url = $records[$i].source_url
                right_source_url = $records[$j].source_url
                left_domain = $records[$i].domain
                right_domain = $records[$j].domain
                shingle_jaccard = [Math]::Round($similarity, 6)
                review_status = 'needs_human_review_not_automatically_removed'
            })
        }
    }
}

$pairArray = $pairs.ToArray()
$report = [ordered]@{
    input_file = $InputFile
    input_sha256 = (Get-FileHash -LiteralPath $inputPath -Algorithm SHA256).Hash.ToLowerInvariant()
    records_scanned = $records.Count
    shingle_size = $ShingleSize
    similarity_metric = 'Jaccard over unique normalized token shingles'
    threshold = $Threshold
    candidate_pairs = $pairs.Count
    pairs = $pairArray
    warning = 'Near-duplicate score is a review signal, not proof of copied content. No records were modified or removed.'
    generated_at = (Get-Date).ToUniversalTime().ToString('o')
}
$parent = Split-Path -Parent $outputPath
if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
$utf8 = New-Object System.Text.UTF8Encoding($false)
[IO.File]::WriteAllText($outputPath, (ConvertTo-Json -InputObject $report -Depth 12), $utf8)
[pscustomobject]@{ input = $inputPath; records = $records.Count; candidate_pairs = $pairs.Count; output = $outputPath } | Format-List
