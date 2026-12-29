# Hana corpus manual review worksheet

Generated from data/language/corpus/hana-corpus-1798441676-1/manifest.json.

## Files

- hana_corpus_manual_review_20261229.csv: one row per source record, including the source URL, revision metadata, claimed license, source hash, current automated review metadata, and the full text supplied for review.

## Required human review

For each row, a qualified human reviewer should independently:

1. Open the exact source URL and revision where available.
2. Confirm the source's license and whether the collected material may be used for model training; record the evidence and any attribution/share-alike obligations.
3. Compare the supplied text with the source and assess factuality, quality, privacy, and safety.
4. Fill human_reviewer_name, human_reviewed_at, human_license_decision, human_content_decision, and human_notes.

Use only the values approved, rejected, or needs_changes for each decision field. A blank or pending decision is not approval.

## Important

- Existing reviewer_existing values such as opencode-agent are provenance from automated processing, not proof of human identity or human approval.
- source_license_verified_flag is a manifest flag, not independent proof that the exact source revision is cleared for training.
- Do not edit the source manifest or training exports as part of this worksheet.
- This CSV is a review aid only. Filling it does not authenticate the reviewer or change corpus eligibility. A separate authenticated review workflow must validate and record any final decision.
