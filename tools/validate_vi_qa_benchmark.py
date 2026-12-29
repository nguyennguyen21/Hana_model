#!/usr/bin/env python3
"""Validate the standalone Hana Vietnamese QA benchmark and its source evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "reports" / "language" / "benchmark"
MANIFEST_PATH = PACKAGE / "manifest.json"
CASES_PATH = PACKAGE / "cases.jsonl"
HEX_SHA256 = re.compile(r"^[a-f0-9]{64}$")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fail(message: str) -> None:
    raise ValueError(message)


def load_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for line_number, line in enumerate(CASES_PATH.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            fail(f"cases.jsonl:{line_number}: blank lines are not allowed")
        try:
            case = json.loads(line)
        except json.JSONDecodeError as exc:
            fail(f"cases.jsonl:{line_number}: invalid JSON: {exc}")
        if not isinstance(case, dict):
            fail(f"cases.jsonl:{line_number}: each record must be an object")
        cases.append(case)
    return cases


def validate_case(case: dict[str, Any], index: int, seen: set[str]) -> None:
    prefix = f"case[{index}]"
    required = {"case_id", "category", "language", "difficulty", "instruction", "input", "gold_answer", "answer_requirements", "provenance", "citation_policy", "rubric_id", "review", "evaluation"}
    missing = required - case.keys()
    if missing:
        fail(f"{prefix}: missing fields: {', '.join(sorted(missing))}")
    case_id = case["case_id"]
    if not isinstance(case_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]+", case_id):
        fail(f"{prefix}: invalid case_id")
    if case_id in seen:
        fail(f"{prefix}: duplicate case_id {case_id}")
    seen.add(case_id)
    if case["language"] != "vi" or case["difficulty"] not in {"basic", "intermediate", "advanced"}:
        fail(f"{case_id}: invalid language or difficulty")
    for field in ("instruction", "gold_answer", "category", "rubric_id"):
        if not isinstance(case[field], str) or not case[field].strip():
            fail(f"{case_id}: {field} must be a non-empty string")
    if not isinstance(case["answer_requirements"], list) or not case["answer_requirements"]:
        fail(f"{case_id}: answer_requirements must be a non-empty list")

    provenance = case["provenance"]
    for field in ("kind", "path", "sha256", "line_start", "line_end", "quote"):
        if field not in provenance:
            fail(f"{case_id}: provenance missing {field}")
    if provenance["kind"] != "repository_document" or not HEX_SHA256.fullmatch(provenance["sha256"]):
        fail(f"{case_id}: unsupported provenance kind or invalid SHA-256")
    source_path = (ROOT / provenance["path"]).resolve()
    if not source_path.is_relative_to(ROOT) or not source_path.is_file():
        fail(f"{case_id}: source path is missing or outside repository: {provenance['path']}")
    source_bytes = source_path.read_bytes()
    actual_hash = sha256(source_bytes)
    if actual_hash != provenance["sha256"]:
        fail(f"{case_id}: source SHA-256 mismatch for {provenance['path']}: {actual_hash}")
    source_lines = source_bytes.decode("utf-8").splitlines()
    start, end = provenance["line_start"], provenance["line_end"]
    if not isinstance(start, int) or not isinstance(end, int) or start < 1 or end < start or end > len(source_lines):
        fail(f"{case_id}: invalid provenance line range")
    excerpt = "\n".join(source_lines[start - 1 : end])
    if provenance["quote"] not in excerpt:
        fail(f"{case_id}: provenance quote does not occur in cited line range")

    review = case["review"]
    if review.get("status") not in {"pending", "approved", "rejected", "needs_revision"}:
        fail(f"{case_id}: invalid review status")
    if review["status"] == "approved":
        if not review.get("reviewer") or not review.get("reviewed_at"):
            fail(f"{case_id}: approved case requires reviewer and reviewed_at")
    elif review.get("reviewer") is not None or review.get("reviewed_at") is not None:
        fail(f"{case_id}: unapproved case cannot claim reviewer or reviewed_at")

    evaluation = case["evaluation"]
    if evaluation.get("training_eligible") is not False:
        fail(f"{case_id}: benchmark cases must remain training_eligible=false")
    if evaluation.get("partition") not in {"development", "validation", "test"}:
        fail(f"{case_id}: invalid evaluation partition")
    if not isinstance(evaluation.get("case_weight"), (int, float)) or evaluation["case_weight"] <= 0:
        fail(f"{case_id}: case_weight must be positive")


def validate() -> list[str]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    cases_bytes = CASES_PATH.read_bytes()
    cases_hash = sha256(cases_bytes)
    if manifest.get("cases_sha256") != cases_hash:
        fail(f"manifest cases_sha256 mismatch: expected {cases_hash}")
    cases = load_cases()
    if manifest.get("case_count") != len(cases):
        fail(f"manifest case_count={manifest.get('case_count')} but found {len(cases)}")
    if manifest.get("language") != "vi" or manifest.get("purpose") != "independent_language_quality_evaluation":
        fail("manifest language or purpose is invalid")
    policy = manifest.get("policy", {})
    for key in ("training_eligible", "automatic_approval_allowed"):
        if policy.get(key) is not False:
            fail(f"manifest policy.{key} must be false")
    if policy.get("held_out_from_training") is not True or policy.get("requires_human_review_before_scoring") is not True:
        fail("manifest must keep cases held out and require human review before scoring")

    seen: set[str] = set()
    for index, case in enumerate(cases, 1):
        validate_case(case, index, seen)
    counts = Counter(case["category"] for case in cases)
    if dict(counts) != manifest.get("categories"):
        fail(f"manifest category counts do not match cases: {dict(counts)}")
    if manifest.get("status") == "approved_for_evaluation" and any(case["review"]["status"] != "approved" for case in cases):
        fail("benchmark cannot be approved while any case is not human-approved")
    return [f"Valid benchmark: {manifest['benchmark_id']} v{manifest['benchmark_version']}", f"Cases: {len(cases)} across {len(counts)} categories", f"cases.jsonl SHA-256: {cases_hash}", f"Human review: {sum(c['review']['status'] == 'approved' for c in cases)}/{len(cases)} approved", "Source file hashes and quoted line evidence: verified"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-hash", action="store_true", help="print cases.jsonl SHA-256 and exit")
    args = parser.parse_args()
    try:
        if args.print_hash:
            print(sha256(CASES_PATH.read_bytes()))
            return 0
        for message in validate():
            print(f"PASS: {message}")
        return 0
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
