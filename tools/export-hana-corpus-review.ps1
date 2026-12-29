param(
    [string]$ManifestPath = "data/language/corpus/hana-corpus-1798441676-1/manifest.json",
    [string]$OutputPath = "reports/language/review/hana_corpus_manual_review_20261229.csv"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $ManifestPath -PathType Leaf)) {
    throw "Corpus manifest not found: $ManifestPath"
}

$manifest = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
$rows = foreach ($record in @($manifest.records)) {
    [pscustomobject][ordered]@{
        sample_id = [string]$record.sample_id
        language = [string]$record.language
        domain = [string]$record.domain
        task_type = [string]$record.task_type
        source_title = [string]$record.source.title
        source_publisher = [string]$record.source.publisher
        source_url = [string]$record.source.url
        source_revision_id = [string]$record.source.revision_id
        source_revision_timestamp = [string]$record.source.revision_timestamp
        source_license = [string]$record.source.license
        source_license_url = [string]$record.source.license_url
        source_license_verified_flag = [bool]$record.source_license_verified
        license_evidence_url = [string]$record.review.license_evidence_url
        content_sha256 = [string]$record.source.content_sha256
        review_status_existing = [string]$record.review.status
        reviewer_existing = [string]$record.review.reviewer
        notes_existing = [string]$record.review.notes
        text_for_review = [string]$record.text
        human_reviewer_name = ""
        human_reviewed_at = ""
        human_license_decision = "pending"
        human_content_decision = "pending"
        human_notes = ""
    }
}

$parent = Split-Path -Parent $OutputPath
if ($parent) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
$absoluteOutput = Join-Path (Get-Location) $OutputPath
$rows | Export-Csv -LiteralPath $absoluteOutput -NoTypeInformation -Encoding UTF8

$summary = [ordered]@{
    generated_at_utc = [DateTime]::UtcNow.ToString("o")
    manifest_path = $ManifestPath
    output_path = $OutputPath
    records_exported = @($rows).Count
    original_manifest_modified = $false
    decisions_default_to_pending = $true
    note = "Review worksheet only. Existing automated reviewer labels are retained as provenance, not treated as human approval. This export does not approve, reject, or alter any corpus record."
}
$summary | ConvertTo-Json -Depth 5
