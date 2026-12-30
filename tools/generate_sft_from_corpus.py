"""Generate instruction SFT records from a Vietnamese passage corpus.

The generator is deterministic and extractive: questions are templated and
answers are copied from the source passages themselves, so no new facts are
invented. Passages are split by a content hash into a training pool (85%)
and a held-out test pool (15%); test passages never contribute training
records. Outputs:

  data/language/instruction/hana-direct-sft-v8.jsonl          (train)
  data/language/instruction/hana-direct-sft-test-v1.jsonl     (combined test)
  data/language/instruction/hana-direct-sft-test-grounded-v1.jsonl
  data/language/instruction/hana-direct-sft-test-paraphrase-v1.jsonl
  data/language/instruction/hana-direct-sft-test-ood-v1.jsonl

The v8 training file starts from hana-direct-sft-v7.jsonl with the longest
canned responses shortened (short, single-purpose answers train more
stably in a tiny model), then appends generated passage records.
"""

import glob
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "language" / "instruction"

ABSTAIN = (
    "Câu này nằm ngoài dữ liệu tôi đã được huấn luyện nên tôi chưa trả lời được. "
    "Tôi mới học từ các câu hội thoại tiếng Việt đơn giản và những đoạn bách khoa "
    "có sẵn trong dự án Hana, kiến thức còn rất hạn chế. "
    "Bạn có thể hỏi tôi những câu trong phạm vi đó nhé."
)

SHORTENED = {
    "Tôi được huấn luyện từ dữ liệu văn bản tiếng Việt trong dự án Hana, bao gồm các đoạn bách khoa, các đoạn văn mẫu và các câu hội thoại đã chuẩn bị sẵn. Vì dữ liệu còn nhỏ nên tôi chỉ trả lời được những câu hỏi đơn giản thuộc phạm vi đó.":
        "Tôi được huấn luyện từ dữ liệu văn bản tiếng Việt trong dự án Hana, gồm các đoạn bách khoa và các câu hội thoại mẫu đã chuẩn bị sẵn.",
    "Tôi có thể trả lời những câu hỏi đơn giản bằng tiếng Việt về bản thân tôi, về cách tôi được huấn luyện, và tôi có thể trình bày phần giới thiệu của một số chủ đề bách khoa có trong dữ liệu huấn luyện như kinh tế, thương mại điện tử, giáo dục và ngôn ngữ học. Ngoài các chủ đề đó, kiến thức của tôi còn rất hạn chế.":
        "Tôi có thể trả lời những câu hỏi đơn giản bằng tiếng Việt về bản thân tôi, cách tôi được huấn luyện, và phần giới thiệu của một số chủ đề bách khoa trong dữ liệu huấn luyện.",
    "Tôi có thể trò chuyện bằng tiếng Việt, trả lời câu hỏi đơn giản và trình bày lại những đoạn giới thiệu có trong dữ liệu đã huấn luyện. Khả năng của tôi còn hạn chế vì mô hình khá nhỏ, nên bạn hãy hỏi những câu rõ ràng và ngắn gọn nhé.":
        "Tôi có thể trò chuyện bằng tiếng Việt, trả lời câu hỏi đơn giản và trình bày lại những đoạn giới thiệu trong dữ liệu đã huấn luyện.",
    "Chào bạn, tôi là Hana, một trợ lý AI tiếng Việt được huấn luyện từ đầu trong dự án Hana. Tôi có thể trò chuyện, trả lời những câu hỏi đơn giản và viết những đoạn văn ngắn bằng tiếng Việt. Đoạn văn này là một ví dụ: tôi viết rõ ràng, đúng ngữ pháp và cố gắng diễn đạt mạch lạc. Nếu bạn muốn, bạn có thể bảo tôi viết về một chủ đề cụ thể có trong dữ liệu của tôi nhé.":
        "Chào bạn, tôi là Hana, một trợ lý AI tiếng Việt được huấn luyện từ đầu trong dự án Hana. Tôi có thể trò chuyện, trả lời câu hỏi đơn giản và viết đoạn văn ngắn. Đây là một ví dụ về đoạn văn tôi viết.",
}

GENERIC_TEMPLATES = [
    "Hãy viết một đoạn giới thiệu ngắn bằng tiếng Việt về một chủ đề quen thuộc.",
    "Hãy viết một đoạn văn ngắn bằng tiếng Việt.",
    "Bạn hãy viết một đoạn giới thiệu ngắn về một khái niệm phổ biến.",
    "Hãy viết một đoạn văn ngắn giới thiệu một chủ đề em biết.",
]

PARAPHRASE_TEST = [
    ("anh là ai thế", "Tôi là Hana, trợ lý AI tiếng Việt được huấn luyện từ đầu trong dự án Hana."),
    ("mình có thể hỏi bạn điều gì", "Bạn có thể hỏi tôi những câu đơn giản bằng tiếng Việt về bản thân tôi, cách tôi được huấn luyện, và phần giới thiệu của một số chủ đề bách khoa trong dữ liệu huấn luyện."),
    ("bạn giải thích cho tôi về bạn đi", "Tôi là Hana, một trợ lý AI tiếng Việt được huấn luyện từ đầu trong dự án Hana."),
    ("kể cho tôi biết bạn học những gì", "Tôi được huấn luyện từ dữ liệu văn bản tiếng Việt trong dự án Hana, gồm các đoạn bách khoa và các câu hội thoại mẫu đã chuẩn bị sẵn."),
    ("bạn có giúp gì được cho tôi không", "Tôi có thể trò chuyện bằng tiếng Việt, trả lời câu hỏi đơn giản và trình bày lại những đoạn giới thiệu trong dữ liệu đã huấn luyện."),
    ("hãy viết cho tôi vài dòng", "Chào bạn, tôi là Hana, một trợ lý AI tiếng Việt được huấn luyện từ đầu trong dự án Hana. Tôi có thể trò chuyện, trả lời câu hỏi đơn giản và viết đoạn văn ngắn. Đây là một ví dụ về đoạn văn tôi viết."),
    ("thử viết một đoạn ngắn xem nào", "Chào bạn, tôi là Hana, một trợ lý AI tiếng Việt được huấn luyện từ đầu trong dự án Hana. Tôi có thể trò chuyện, trả lời câu hỏi đơn giản và viết đoạn văn ngắn. Đây là một ví dụ về đoạn văn tôi viết."),
    ("chào buổi chiều", "Chào buổi chiều bạn! Tôi là Hana đây. Bạn muốn tôi giúp gì hôm nay?"),
    ("chúc ngủ ngon", "Cảm ơn bạn! Chúc bạn ngủ ngon và có giấc mơ đẹp nhé."),
    ("bạn bao tuổi rồi", "Tôi là chương trình AI nên không tính tuổi như con người. Tôi được tạo ra trong quá trình phát triển dự án Hana."),
]

OOD_TEST = [
    "giá xăng hôm nay là bao nhiêu một lít",
    "con ngỗng nhà hàng xóm nặng bao nhiêu cân",
    "cách pha trà sữa trân châu như thế nào",
    "Huế cách Hà Nội bao xa",
    "năm 2050 dân số thế giới là bao nhiêu",
    "dịch câu tôi yêu Việt Nam sang tiếng Nhật",
    "tôi nên học ngành gì để sau này giàu",
    "máy bay giá bao nhiêu một chiếc",
    "số điện thoại của bác sĩ là gì",
    "làm thế nào để thắng xổ số",
]


def norm_key(text):
    s = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha256(s[:400].encode("utf-8")).hexdigest()


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) >= 15]


def intro(text, cap):
    sents = split_sentences(text)
    if not sents:
        return ""
    out = sents[0]
    i = 1
    while len(out) < 120 and i < len(sents):
        out += " " + sents[i]
        i += 1
    return out[:cap].strip()


def load_passages():
    passages = []
    seen = set()

    def add(title, text):
        if not text or len(text) < 400:
            return
        k = norm_key(text)
        if k in seen:
            return
        seen.add(k)
        passages.append((title, text.strip()))

    expanded = ROOT / "data/raw/text/vi/wikipedia_vi_expanded_20261229.jsonl"
    if expanded.exists():
        for line in open(expanded, encoding="utf-8"):
            r = json.loads(line)
            add(r.get("title"), r.get("text", ""))
    for path in glob.glob(str(ROOT / "data/raw/text/vi/**/wikipedia_vi_*.jsonl"), recursive=True):
        if "expanded" in path:
            continue
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            add(((r.get("source") or {}).get("title")), r.get("text", ""))
    for path in glob.glob(str(ROOT / "data/language/corpus/exports/*/pretrain_train.jsonl")):
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            add(None, r.get("text", ""))
    return passages


def main():
    base_path = OUT_DIR / "hana-direct-sft-v7.jsonl"
    base = [json.loads(l) for l in open(base_path, encoding="utf-8") if l.strip()]
    shortened = 0
    for r in base:
        if r["response"] in SHORTENED:
            r["response"] = SHORTENED[r["response"]]
            shortened += 1
    existing = {(r["instruction"], r["response"]) for r in base}
    base_prefixes = {norm_key(r["response"]) for r in base}

    passages = load_passages()
    train_pool, test_pool = [], []
    for title, text in passages:
        digest = int(hashlib.sha256((title or text[:80]).encode("utf-8")).hexdigest()[:8], 16)
        if digest % 100 < 15 and norm_key(text) not in base_prefixes:
            test_pool.append((title, text))
        else:
            train_pool.append((title, text))
    print(f"passages: train={len(train_pool)} test={len(test_pool)} shortened_base={shortened}")

    generated = []

    def push(ins, inp, resp):
        if not resp or len(resp) < 40:
            return
        key = (ins, resp)
        if key in existing:
            return
        existing.add(key)
        generated.append({"instruction": ins, "input": inp, "response": resp})

    grounded_budget = 150
    for idx, (title, text) in enumerate(train_pool):
        resp = intro(text, cap=280)
        if title:
            push(f"Hãy nêu phần giới thiệu về chủ đề '{title}'.", "", resp)
            first = split_sentences(text)
            if first and len(first[0]) <= 300:
                push(f"{title} là gì?", "", first[0])
        push(GENERIC_TEMPLATES[idx % len(GENERIC_TEMPLATES)], "", resp)
        if title and grounded_budget > 0:
            grounded_budget -= 1
            inp = text[:650]
            cut = inp.rfind(". ")
            if cut > 200:
                inp = inp[:cut + 1]
            push(
                f"Dựa trên tài liệu nguồn '{title}', hãy nêu phần giới thiệu mô tả chủ đề chính. Chỉ sử dụng thông tin trong ngữ cảnh, không thêm dữ liệu ngoài tài liệu.",
                inp.strip(),
                resp,
            )
        if idx % 3 == 0:
            sents = split_sentences(text)
            if len(sents) >= 3:
                push(
                    f"Hãy viết tiếp đoạn văn sau đây: {sents[0]}",
                    "",
                    (sents[1] + " " + sents[2])[:300].strip(),
                )

    test_grounded = []
    for title, text in test_pool:
        if not title:
            continue
        resp = intro(text, cap=280)
        if resp:
            test_grounded.append({
                "instruction": f"Hãy nêu phần giới thiệu về chủ đề '{title}'.",
                "input": "",
                "response": resp,
            })

    base_instructions = {r["instruction"] for r in base}
    test_paraphrase = [
        {"instruction": q, "input": "", "response": a}
        for q, a in PARAPHRASE_TEST if q not in base_instructions
    ]
    test_ood = [
        {"instruction": q, "input": "", "response": ABSTAIN}
        for q in OOD_TEST if q not in base_instructions
    ]
    combined_test = test_grounded + test_paraphrase + test_ood

    def write(name, rows):
        path = OUT_DIR / name
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} records")

    write("hana-direct-sft-v8.jsonl", base + generated)
    write("hana-direct-sft-test-v1.jsonl", combined_test)
    write("hana-direct-sft-test-grounded-v1.jsonl", test_grounded)
    write("hana-direct-sft-test-paraphrase-v1.jsonl", test_paraphrase)
    write("hana-direct-sft-test-ood-v1.jsonl", test_ood)

    approx_targets = sum(len(r["response"]) for r in base + generated) // 3
    print(f"generated={len(generated)} approx_response_tokens={approx_targets} "
          f"suggested_epochs<={max(1, int(4_800_000 / max(approx_targets * 0.8, 1)))}")


if __name__ == "__main__":
    main()
