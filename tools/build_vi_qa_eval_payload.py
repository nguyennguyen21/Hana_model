#!/usr/bin/env python3
"""Build a held-out Hana API evaluation-set payload after human approval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from validate_vi_qa_benchmark import CASES_PATH, MANIFEST_PATH, validate

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "reports/language/benchmark/evaluation-set-payload.json"
CATEGORY_MAP = {
    "multi_turn_context": "conversation",
    "data_governance": "general_knowledge",
    "model_limitations": "reasoning",
}


def build_payload() -> dict:
    validate()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    cases = [json.loads(line) for line in CASES_PATH.read_text(encoding="utf-8").splitlines()]
    if manifest.get("status") != "approved_for_evaluation":
        raise ValueError("manifest.status must be approved_for_evaluation after human sign-off")
    pending = [case["case_id"] for case in cases if case["review"]["status"] != "approved"]
    if pending:
        raise ValueError(f"Cases still awaiting human approval: {', '.join(pending)}")
    if len(cases) < 2:
        raise ValueError("Hana evaluation sets require at least two approved cases")

    evaluation_cases = []
    for case in cases:
        provenance = case["provenance"]
        source_reference = (
            f"{provenance['path']}#L{provenance['line_start']}-L{provenance['line_end']} "
            f"sha256:{provenance['sha256']} case:{case['case_id']}"
        )
        rubric = "Yêu cầu bắt buộc: " + "; ".join(case["answer_requirements"])
        evaluation_cases.append(
            {
                "category": CATEGORY_MAP.get(case["category"], "conversation"),
                "instruction": case["instruction"],
                "input": case.get("input", ""),
                "expected_response": case["gold_answer"],
                "source_reference": source_reference,
                "scoring_rubric": rubric,
            }
        )

    return {
        "name": f"{manifest['name']} v{manifest['benchmark_version']}",
        "partition": "test",
        "cases": evaluation_cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        payload = build_payload()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"PASS: Wrote {len(payload['cases'])} human-approved held-out cases to {args.output}")
        print("PASS: training_eligible=false by API evaluation-set contract; payload is not an SFT dataset")
        return 0
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"BLOCKED: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
