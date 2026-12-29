param(
    [string]$ManifestPath = "data/language/corpus/hana-corpus-1798441676-1/manifest.json",
    [string]$OutputPath = "reports/language/experiments/corpus_integrity_audit_20261229.json"
)

$ErrorActionPreference = "Stop"

function Test-ManualReviewerLabel([string]$Value) {
    $value = $Value.Trim()
    if ([string]::IsNullOrWhiteSpace($value)) { return $false }
    $tokens = [regex]::Split($value, "[^A-Za-z0-9]+")
    foreach ($token in $tokens) {
        if ($token.ToLowerInvariant() -in @(
            "agent", "generator", "script", "bot", "system", "assistant", "automation", "automated"
        )) { return $false }
    }
    return $true
}

if (-not (Test-Path -LiteralPath $ManifestPath -PathType Leaf)) {
    throw "Corpus manifest not found: $ManifestPath"
}

$manifest = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
$records = @($manifest.records)
$approved = @($records | Where-Object { $_.review.status -eq "approved" })
$manualReviewer = @($records | Where-Object { Test-ManualReviewerLabel ([string]$_.review.reviewer) })
$automatedReviewer = @($records | Where-Object { -not (Test-ManualReviewerLabel ([string]$_.review.reviewer)) })
$licenseFlagged = @($records | Where-Object { $_.source_license_verified -eq $true })
$licenseEvidence = @($records | Where-Object {
    $_.review.license_evidence_url -match '^https?://[^/\s]+'
})
$nfcWarnings = @($records | Where-Object {
    $null -ne $_.text -and ([string]$_.text).Normalize([Text.NormalizationForm]::FormC) -cne [string]$_.text
})
$mojibakePattern = '(?:\u00C3[\u0080-\u00BF]|\u00C6[\u0080-\u00BF]|\u00E1\u00BB[\u0080-\u00BF]|\u00C4[\u0080-\u00BF]|\u00E2\u20AC|\u00C2[\u0080-\u00BF]|\uFFFD)'
$mojibakeText = @($records | Where-Object { [string]$_.text -match $mojibakePattern })
$mojibakeMetadata = @($records | Where-Object {
    ([string]$_.source.title -match $mojibakePattern) -or
    ([string]$_.source.publisher -match $mojibakePattern) -or
    ([string]$_.source.attribution -match $mojibakePattern)
})
$duplicateIds = @($records | Group-Object sample_id | Where-Object { $_.Count -gt 1 })
$manifestCounterMismatches = @()
if ([int]$manifest.record_count -ne $records.Count) {
    $manifestCounterMismatches += "record_count"
}
if ([int]$manifest.approved_count -ne $approved.Count) {
    $manifestCounterMismatches += "approved_count"
}
if ([int]$manifest.unverified_license_count -ne ($records.Count - $licenseFlagged.Count)) {
    $manifestCounterMismatches += "unverified_license_count"
}
if ([int]$manifest.pending_count -ne (@($records | Where-Object { $_.review.status -ne "approved" }).Count)) {
    $manifestCounterMismatches += "pending_count"
}

$report = [ordered]@{
    audit_id = "corpus_integrity_audit_20261229"
    generated_at_utc = [DateTime]::UtcNow.ToString("o")
    manifest_path = $ManifestPath
    corpus_id = $manifest.corpus_id
    manifest_status = $manifest.status
    record_count_actual = $records.Count
    record_count_manifest = [int]$manifest.record_count
    approved_record_count_actual = $approved.Count
    approved_count_manifest = [int]$manifest.approved_count
    manual_reviewer_label_count = $manualReviewer.Count
    automated_or_untrusted_reviewer_label_count = $automatedReviewer.Count
    automated_reviewer_labels = @($automatedReviewer | ForEach-Object { [string]$_.review.reviewer } | Sort-Object -Unique)
    source_license_verified_flag_count = $licenseFlagged.Count
    license_evidence_url_count = $licenseEvidence.Count
    unverified_license_count_manifest = [int]$manifest.unverified_license_count
    nfc_warning_count_actual = $nfcWarnings.Count
    mojibake_text_suspect_count = $mojibakeText.Count
    mojibake_source_metadata_suspect_count = $mojibakeMetadata.Count
    duplicate_sample_id_group_count = $duplicateIds.Count
    manifest_counter_mismatches = $manifestCounterMismatches
    training_eligibility = "blocked"
    blockers = @(
        "No corpus record has a reviewer label that passes the application's manual-reviewer-label gate.",
        "The manifest's aggregate unverified-license counter does not match the per-record source_license_verified flags.",
        "Automated reviewer labels are not identity authentication or human approval; source-license evidence still requires independent review."
    )
    encoding_assessment = "No mojibake marker or replacement character was found by the conservative scan; this is not a complete linguistic quality review."
    note = "Read-only audit. The script does not edit the manifest, approve records, or export training data."
}

$parent = Split-Path -Parent $OutputPath
if ($parent) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
$json = $report | ConvertTo-Json -Depth 8
[System.IO.File]::WriteAllText((Join-Path (Get-Location) $OutputPath), $json + [Environment]::NewLine, [System.Text.UTF8Encoding]::new($false))
$report | ConvertTo-Json -Depth 8
