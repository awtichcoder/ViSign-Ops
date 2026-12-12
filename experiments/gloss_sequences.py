"""Bộ chuỗi gloss CỐ ĐỊNH cho thí nghiệm A, B (GĐ7) và cổng phát hành (GĐ6).

    python -m experiments.gloss_sequences            # sinh lại file (cùng seed -> cùng nội dung)
    python -m experiments.gloss_sequences --check    # kiểm tra file khớp với code sinh

File: experiments/sequences/gloss_sequences_v1.json. Đổi bộ chuỗi thì tăng VERSION, không sửa file cũ: kết quả cũ phải so được.

120 chuỗi từ 31 từ của từ điển:
- độ dài 1 (12 chuỗi, không gọi LLM) và 2-5 (mỗi độ dài 27 chuỗi);
- một nửa theo mẫu câu hợp lý ("template": người + hành động + số + tháng...), một nửa ngẫu nhiên ("random": chuỗi khó,
  có thể không thành câu), ngẫu nhiên ưu tiên từ ít gặp để mọi từ đều xuất hiện;
- 1/3 số chuỗi có 1-2 gloss độ tin cậy thấp (0,30-0,59, dưới ngưỡng uncertain 0,6). Gloss còn lại 0,80-0,99, như dải
  mà cổng nhận dạng (ngưỡng 0,8) thật sự phát ra.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from backend.config import ROOT
from backend.vocab import load_vocab

VERSION = 1
SEED = 20261212
PATH = ROOT / "experiments" / "sequences" / f"gloss_sequences_v{VERSION}.json"
LENGTHS = {1: 12, 2: 27, 3: 27, 4: 27, 5: 27}
LOW, HIGH = (0.30, 0.59), (0.80, 0.99)

PERSON = ("chúng tôi", "bạn", "bố", "mẹ", "ông bà", "chị", "em trai")
GREET = ("chào", "xin lỗi", "tạm biệt", "ILY")
VERB = ("làm việc", "đi", "đi học", "giúp đỡ", "hiểu")
NUM = ("một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín", "mười")
TEMPLATES: dict[int, tuple[tuple[tuple[str, ...], ...], ...]] = {
    2: ((GREET, PERSON), (PERSON, VERB), (PERSON, ("vui mừng",)), (NUM, ("tháng",)), (("đi",), ("đồ ăn",)),
        (PERSON, ("sức khỏe",))),
    3: ((PERSON, VERB, PERSON), (GREET, PERSON, PERSON), (PERSON, ("sức khỏe",), ("vui mừng",)),
        (("mười",), ("một", "hai"), ("tháng",)), (PERSON, ("giúp đỡ",), ("đồ ăn",))),
    4: ((PERSON, VERB, NUM, ("tháng",)), (GREET, PERSON, PERSON, VERB), (PERSON, ("vui mừng",), PERSON, ("sức khỏe",))),
    5: ((GREET, PERSON, VERB, NUM, ("tháng",)), (PERSON, VERB, PERSON, NUM, ("tháng",)),
        (PERSON, PERSON, ("đi",), NUM, ("tháng",))),
}


def _template(k: int, i: int, rng: random.Random) -> list[str]:
    while True:
        slots = TEMPLATES[k][i % len(TEMPLATES[k])]
        out = [rng.choice(s) for s in slots]
        if len(set(out)) == k:
            return out


def build(seed: int = SEED) -> dict[str, Any]:
    rng = random.Random(seed)
    labels = load_vocab().labels
    used: Counter[str] = Counter()
    seen: set[tuple[str, ...]] = set()
    rows: list[dict[str, Any]] = []
    for k, n in LENGTHS.items():
        for i in range(n):
            kind = "template" if (k > 1 and i % 2 == 0) else "random"
            for attempt in range(1000):
                if kind == "template":
                    gl = _template(k, i // 2 + attempt, rng)
                else:                                   # ưu tiên từ ít gặp, hòa thì ngẫu nhiên
                    gl = sorted(labels, key=lambda g: (used[g], rng.random()))[:k]
                    rng.shuffle(gl)
                if tuple(gl) not in seen:
                    break
            seen.add(tuple(gl))
            used.update(gl)
            n_low = 0 if i % 3 else (2 if (k >= 3 and i % 9 == 0) else 1)
            low = set(rng.sample(range(k), n_low))
            rows.append({"id": f"s{len(rows):03d}", "kind": kind, "n": k, "n_low": n_low,
                         "glosses": [[g, round(rng.uniform(*(LOW if j in low else HIGH)), 2)] for j, g in enumerate(gl)]})
    return {"version": VERSION, "seed": seed, "vocab_size": len(labels), "n": len(rows), "lengths": LENGTHS,
            "sequences": rows}


def dumps(data: dict[str, Any]) -> str:
    """JSON mỗi chuỗi một dòng (dễ đọc diff)."""
    head = json.dumps({k: v for k, v in data.items() if k != "sequences"}, ensure_ascii=False)[:-1]
    return head + ', "sequences": [\n' + ",\n".join(json.dumps(r, ensure_ascii=False) for r in data["sequences"]) + "\n]}\n"


def load(path: Path = PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def items(row: dict[str, Any]) -> list[tuple[str, float]]:
    return [(g, float(c)) for g, c in row["glosses"]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    text = dumps(build())
    if args.check:
        ok = PATH.exists() and PATH.read_text(encoding="utf-8") == text
        print("khớp" if ok else "KHÔNG khớp: chạy lại không có --check, hoặc tăng VERSION")
        return 0 if ok else 1
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_text(text, encoding="utf-8", newline="\n")
    c = Counter(g for r in build()["sequences"] for g, _ in r["glosses"])
    print(f"{PATH}: {build()['n']} chuỗi; mỗi từ xuất hiện {min(c.values())}-{max(c.values())} lần")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
