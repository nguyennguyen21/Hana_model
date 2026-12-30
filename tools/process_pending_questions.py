"""Cluster pending (gate-refused) questions and route them.

Reads data/pending_questions.jsonl (written by the intent gate in the
experimental preview endpoint), clusters by folded-token Dice similarity
against the most frequent phrasing, and compares each cluster with the
seed set:

- best seed Dice >= 0.55  -> in_scope_candidate: written to
  data/pending_review.jsonl with the matched seed record's canonical
  response for human review (never auto-trained).
- otherwise              -> out_of_scope: written to data/reject_pool.jsonl
  as a training record paired with the standard refusal response.

Also writes data/pending_clusters.json with the full report.
"""

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PENDING = ROOT / "data" / "pending_questions.jsonl"
SEED = ROOT / "data" / "seed_sft.jsonl"
REJECT_POOL = ROOT / "data" / "reject_pool.jsonl"
REVIEW = ROOT / "data" / "pending_review.jsonl"
REPORT = ROOT / "data" / "pending_clusters.json"
CLUSTER_THRESHOLD = 0.55

ABSTAIN = (
    "Câu này nằm ngoài dữ liệu tôi đã được huấn luyện nên tôi chưa trả lời được. "
    "Tôi mới học từ các câu hội thoại tiếng Việt đơn giản và những đoạn bách khoa "
    "có sẵn trong dự án Hana, kiến thức còn rất hạn chế. "
    "Bạn có thể hỏi tôi những câu trong phạm vi đó nhé."
)


def fold_tokens(text):
    s = unicodedata.normalize("NFD", text.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").replace("đ", "d")
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return set(s.split())


def dice(a, b):
    if not a or not b:
        return 0.0
    return 2 * len(a & b) / (len(a) + len(b))


def main():
    if not PENDING.exists():
        print("no pending log yet:", PENDING)
        return
    rows = [json.loads(l) for l in open(PENDING, encoding="utf-8") if l.strip()]
    seed = []
    if SEED.exists():
        seed = [json.loads(l) for l in open(SEED, encoding="utf-8") if l.strip()]
    seed_index = [(fold_tokens(r["instruction"]), r) for r in seed]

    counts = Counter(r["message"] for r in rows)
    clusters = []  # {rep, tokens, count, members}
    for message, count in counts.most_common():
        toks = fold_tokens(message)
        placed = None
        for cluster in clusters:
            if dice(toks, cluster["tokens"]) >= CLUSTER_THRESHOLD:
                placed = cluster
                break
        if placed is None:
            clusters.append({"rep": message, "tokens": toks, "count": count, "members": [message]})
        else:
            placed["count"] += count
            placed["members"].append(message)

    report = []
    reject_pool = []
    review = []
    for cluster in clusters:
        best_score, best_record = 0.0, None
        for toks, record in seed_index:
            score = dice(cluster["tokens"], toks)
            if score > best_score:
                best_score, best_record = score, record
        best_is_abstain = best_record is not None and best_record["response"].startswith(
            ("Câu này nằm ngoài dữ liệu", "Tôi chưa được huấn luyện về chủ đề này", "Xin lỗi, câu hỏi này vượt quá")
        )
        if best_record is not None and best_score >= CLUSTER_THRESHOLD and not best_is_abstain:
            label = "in_scope_candidate"
            review.append({
                "instruction": cluster["rep"],
                "input": "",
                "response": best_record["response"],
                "cluster_count": cluster["count"],
                "best_seed_score": round(best_score, 4),
                "best_seed_instruction": best_record["instruction"],
            })
        else:
            label = "out_of_scope"
            reject_pool.append({
                "instruction": cluster["rep"],
                "input": "",
                "response": ABSTAIN,
            })
        report.append({
            "representative": cluster["rep"],
            "count": cluster["count"],
            "label": label,
            "best_seed_score": round(best_score, 4),
            "best_seed_instruction": best_record["instruction"] if best_record else None,
        })

    report.sort(key=lambda r: -r["count"])
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(REJECT_POOL, "w", encoding="utf-8") as f:
        for r in reject_pool:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(REVIEW, "w", encoding="utf-8") as f:
        for r in review:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"pending={len(rows)} clusters={len(clusters)} "
          f"reject_pool={len(reject_pool)} review={len(review)}")


if __name__ == "__main__":
    main()
