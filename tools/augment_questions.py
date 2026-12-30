"""Controlled question augmentation for the seed SFT set.

Never trains on raw model output (model-collapse guard): every synthetic
record pairs a mechanically transformed *question* with the human-checked
canonical response of its source record. Transforms: first-letter case,
trailing punctuation add/remove, filler words (oi/nhe/vay/the/da), leading
"vay" for questions, and ban<->cau pronoun swap.

Inputs (created if missing):
  data/seed_sft.jsonl          clean human-checked core set (bootstrap:
                               first 811 records of hana-direct-sft-v8.jsonl,
                               which are the shortened v7 core records)
Outputs:
  data/synthetic_aug.jsonl     augmented question variants (deduplicated)
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = ROOT / "data" / "seed_sft.jsonl"
V8 = ROOT / "data/language/instruction/hana-direct-sft-v8.jsonl"
OUT = ROOT / "data" / "synthetic_aug.jsonl"
MAX_SYNTHETIC = 900


def ensure_seed():
    if SEED.exists():
        return
    rows = [json.loads(l) for l in open(V8, encoding="utf-8") if l.strip()][:811]
    SEED.parent.mkdir(parents=True, exist_ok=True)
    with open(SEED, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"bootstrapped seed from v8 head: {len(rows)} records")


def variants(instruction):
    s = instruction.strip()
    out = []
    punct = ""
    core = s
    if core and core[-1] in "?!.":
        punct = core[-1]
        core = core[:-1].rstrip()
    # case of first letter
    for i, ch in enumerate(core):
        if ch.isalpha():
            out.append(core[:i] + ch.upper() + core[i + 1:] + punct)
            out.append(core[:i] + ch.lower() + core[i + 1:] + punct)
            break
    # punctuation variants
    out.append(core)
    out.append(core + "?")
    out.append(core + "!")
    # fillers at the end (before punctuation)
    for filler in (" nhé", " đi", " ạ", " vậy"):
        out.append(core + filler + punct)
    # leading filler for questions
    if core[:1].islower():
        out.append("vậy " + core + punct)
    # pronoun swap ban <-> cau in the question only
    if "bạn" in core:
        out.append(core.replace("bạn", "cậu") + punct)
    if "Bạn" in core:
        out.append(core.replace("Bạn", "Cậu") + punct)
    return [v for v in out if v not in (s, "", instruction)]


def main():
    ensure_seed()
    seed = [json.loads(l) for l in open(SEED, encoding="utf-8") if l.strip()]
    seed_instructions = {r["instruction"] for r in seed}
    seen = set(seed_instructions)
    synthetic = []
    # Short chat-like records only: long grounded/passage instructions are
    # not augmented (their phrasing is already templated in the generator).
    candidates = []
    seen_records = set()
    for r in seed:
        key = (r["instruction"], r["response"])
        if key in seen_records:
            continue
        seen_records.add(key)
        if len(r["instruction"]) > 80 or len(r["response"]) > 320:
            continue
        if "Dựa trên tài liệu" in r["instruction"]:
            continue
        candidates.append(r)
    for r in candidates:
        for v in variants(r["instruction"]):
            if v in seen:
                continue
            seen.add(v)
            synthetic.append({"instruction": v, "input": r.get("input", ""), "response": r["response"]})
            if len(synthetic) >= MAX_SYNTHETIC:
                break
        if len(synthetic) >= MAX_SYNTHETIC:
            break
    with open(OUT, "w", encoding="utf-8") as f:
        for r in synthetic:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"seed={len(seed)} candidates={len(candidates)} synthetic={len(synthetic)} -> {OUT}")


if __name__ == "__main__":
    main()
