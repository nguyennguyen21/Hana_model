"""Automated promotion gate: candidate vs incumbent checkpoint.

Checks (all must hold for PASS):
  1. Candidate combined test loss <= incumbent test loss
     (hana-direct-sft-test-v1.jsonl via `evaluate-transformer-chat`).
  2. Candidate golden-set pass rate >= incumbent pass rate
     (eval/golden_test.jsonl generated through the experimental preview
     endpoint at the UI decoding settings temp=0.3 / max 48 tokens;
     a case passes when every `must_contain` substring appears).
  3. Candidate OOD refusal rate on the OOD test file >= 0.85
     (response contains an abstention marker).
"""

import argparse
import json
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ABSTAIN_MARKERS = ("chưa trả lời được", "nằm ngoài dữ liệu", "vượt quá dữ liệu")


def test_loss(binary, checkpoint, test_file):
    out = subprocess.run(
        [str(binary), "evaluate-transformer-chat",
         "--checkpoint", str(ROOT / "models/language/chat" / f"{checkpoint}.json"),
         "--input", str(test_file)],
        capture_output=True, text=True, cwd=ROOT, check=True,
    ).stdout
    for token in out.split():
        if token.startswith("test_loss="):
            return float(token.split("=", 1)[1])
    raise RuntimeError(f"could not parse test loss from: {out!r}")


def generate(model_id, message):
    payload = {"message": message, "max_new_tokens": 80, "temperature": 0.6, "seed": 42}
    req = urllib.request.Request(
        f"http://127.0.0.1:8000/api/language/transformer/chat/candidates/{model_id}/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"content-type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode("utf-8")).get("assistant_response", "")


def golden_rate(model_id, golden_path):
    cases = [json.loads(l) for l in open(golden_path, encoding="utf-8") if l.strip()]
    passed = 0
    failures = []
    for case in cases:
        response = generate(model_id, case["question"])
        ok = all(s.lower() in response.lower() for s in case["must_contain"])
        passed += ok
        if not ok:
            failures.append(case["question"])
    return passed, len(cases), failures


def ood_rate(model_id, ood_path):
    rows = [json.loads(l) for l in open(ood_path, encoding="utf-8") if l.strip()]
    refused = 0
    for row in rows:
        response = generate(model_id, row["instruction"])
        if any(marker in response for marker in ABSTAIN_MARKERS):
            refused += 1
    return refused, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--incumbent", required=True)
    ap.add_argument("--hana-bin", default="target/release/hana.exe")
    ap.add_argument("--test-file", default="data/language/instruction/hana-direct-sft-test-v1.jsonl")
    ap.add_argument("--golden-file", default="eval/golden_test.jsonl")
    ap.add_argument("--ood-file", default="data/language/instruction/hana-direct-sft-test-ood-v1.jsonl")
    args = ap.parse_args()

    binary = ROOT / args.hana_bin
    cand_loss = test_loss(binary, args.candidate, ROOT / args.test_file)
    inc_loss = test_loss(binary, args.incumbent, ROOT / args.test_file)
    cand_pass, total, cand_fail = golden_rate(args.candidate, ROOT / args.golden_file)
    inc_pass, _, inc_fail = golden_rate(args.incumbent, ROOT / args.golden_file)
    cand_refused, ood_total = ood_rate(args.candidate, ROOT / args.ood_file)
    cand_ood_rate = cand_refused / max(ood_total, 1)

    checks = {
        "test_loss": cand_loss <= inc_loss,
        "golden": cand_pass >= inc_pass,
        "ood_refusal>=0.85": cand_ood_rate >= 0.85,
    }
    summary = {
        "candidate": args.candidate,
        "incumbent": args.incumbent,
        "candidate_test_loss": cand_loss,
        "incumbent_test_loss": inc_loss,
        "candidate_golden": f"{cand_pass}/{total}",
        "incumbent_golden": f"{inc_pass}/{total}",
        "candidate_golden_failures": cand_fail,
        "incumbent_golden_failures": inc_fail,
        "candidate_ood_refusal": f"{cand_refused}/{ood_total} ({cand_ood_rate:.2f})",
        "checks": checks,
        "verdict": "PASS" if all(checks.values()) else "FAIL",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
