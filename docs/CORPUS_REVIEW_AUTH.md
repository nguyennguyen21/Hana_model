# Reviewer authentication for corpus decisions

Corpus decisions now require a reviewer-specific bearer token. The shared
`HANA_API_KEY` only protects dashboard/API access and is never accepted as a
reviewer identity. The free-text reviewer field is informational only.

## Configure reviewers (PowerShell 5.1)

Create a separate random token for each reviewer. Keep the token private and
do not commit it to Git, put it in JSONL, or paste it into a shared report.

```powershell
$bytes = New-Object byte[] 48
[System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
$reviewerToken = [Convert]::ToBase64String($bytes)
$env:HANA_REVIEWER_TOKENS = "reviewer-anh-sang:$reviewerToken"

# Start hana-api.exe from this same PowerShell process so it inherits the
# environment variable. Stop the old server first; do not start a duplicate.
Start-Process -FilePath (Resolve-Path '.\target\release\hana-api.exe').Path `
  -WorkingDirectory (Get-Location).Path -WindowStyle Hidden

# Enter $reviewerToken in the corpus review panel. Do not print it or save it
# in the repository. Keep it in a password manager for future server starts.
Remove-Variable bytes
```

For multiple reviewers, use a semicolon-separated list:
`reviewer-id-1:token-1;reviewer-id-2:token-2`. Each token must contain at least
32 characters. Reviewer IDs become the authenticated identity written to the
manifest audit event. Restart the server after changing the environment.

## Safety properties and limitations

- Missing or invalid reviewer credentials return HTTP 403 before a decision is
  written. This applies to approve, reject, and needs-revision actions.
- The server records the authenticated reviewer ID and identity verification
flag; it ignores client-supplied reviewer names as identity evidence.
- Each decision is appended to `review_audit.jsonl` with a sequence number,
  previous-event hash, and SHA-256 event hash. The manifest stores the last
  committed hash. A broken chain or a mismatch locks further review writes.
- Approval still requires source-specific license evidence, privacy,
  factuality and safety checks, valid grounded evidence, an allowlisted license,
  and no detected personal-data pattern. Passing these checks is not a legal
  opinion or proof that the source owner granted rights.
- Tokens are held in the server process environment and browser session
  storage. Use HTTPS if this service is ever exposed beyond localhost; do not
  expose reviewer tokens over an untrusted network.
- This is a small local reviewer credential mechanism, not a full user
  directory, password-reset system, MFA, or enterprise identity provider.
- The hash chain is tamper-evident, not a digital signature: a privileged local
  administrator who can rewrite both the journal and manifest could rebuild
  the chain. Back up both files and export audit copies to separately controlled
  storage for stronger accountability.

## Audit files

Each corpus stores its decision history in `review_audit.jsonl`; the existing
`review_events` array in `manifest.json` remains a convenient UI projection.
Do not edit either file manually. If the quality report shows `invalid` or
`manifest_mismatch`, stop review activity and restore the matching journal and
manifest pair from backup. Do not reset the hash to the genesis value to bypass
an integrity error.
