"""Tải video tham chiếu từ từ điển QIPEDC (qipedc.moet.gov.vn, Bộ GD&ĐT).

Mỗi gloss có đúng một video (biến thể miền Nam hoặc video duy nhất), mã lấy từ
backend/resources/vocab.json. Nếu QIPEDC không phản hồi, tải bản sao cùng tên từ
SignConnect (Hugging Face: Lakeserl/SignConnect, MIT, chính là video QIPEDC).

Đồng thời đối chiếu tên mục (`qipedc.word`) với danh mục trực tuyến của QIPEDC và ghi
metadata (từ loại, mô tả) vào data/external/qipedc/references.json.

    python -m data_collection.download_references
    python -m data_collection.download_references --gloss chào --gloss "xin lỗi"
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from backend.vocab import QIPEDC_BASE, GlossEntry, load_vocab, normalize_text

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "external" / "qipedc"
MIRROR_URL = "https://huggingface.co/datasets/Lakeserl/SignConnect/resolve/main/Videos"
TIMEOUT_S = 60


def download(urls: list[str], dest: Path) -> str | None:
    """Thử lần lượt các URL. Trả về URL đã dùng, None nếu file đã có sẵn."""
    if dest.exists() and dest.stat().st_size > 0:
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last: Exception | None = None
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT_S) as r, tmp.open("wb") as f:
                f.write(r.read())
            if tmp.stat().st_size == 0:
                raise OSError("file rỗng")
            tmp.replace(dest)
            return url
        except OSError as e:
            last = e
    tmp.unlink(missing_ok=True)
    raise OSError(f"không tải được {dest.name}: {last}")


def fetch_catalog() -> dict[str, dict[str, object]]:
    """Danh mục 4000+ từ của QIPEDC (API mà trang /dictionary dùng): {mã video: mục}."""
    data = urllib.parse.urlencode({"group": 20, "text": ""}).encode()
    req = urllib.request.Request(f"{QIPEDC_BASE}/dictionary/getAll", data=data, method="POST")
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        items = json.loads(r.read().decode("utf-8"))["data"]
    return {it["_id"]: it for it in items}


def check_against_catalog(entries: list[GlossEntry], catalog: dict[str, dict[str, object]]) -> list[str]:
    problems = []
    for e in entries:
        item = catalog.get(e.qipedc.id)
        if item is None:
            problems.append(f"{e.gloss}: mã {e.qipedc.id} không có trên QIPEDC")
        elif normalize_text(str(item["word"])) != normalize_text(e.qipedc.word):
            problems.append(f"{e.gloss}: {e.qipedc.id} trên QIPEDC là '{item['word']}', vocab ghi '{e.qipedc.word}'")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--gloss", action="append", help="chỉ tải gloss này (lặp lại được)")
    ap.add_argument("--no-check", action="store_true", help="bỏ qua đối chiếu danh mục QIPEDC")
    args = ap.parse_args(argv)

    vocab = load_vocab()
    entries = [vocab.find(g) for g in args.gloss] if args.gloss else vocab.with_qipedc
    no_ref = [e.gloss for e in entries if e.qipedc is None]
    if no_ref:
        ap.error(f"{no_ref} không có video QIPEDC (nhóm asl_extra, xem docs/data_sources.md)")

    problems: list[str] = []
    if not args.no_check:
        try:
            catalog = fetch_catalog()
        except OSError as ex:
            print(f"  ! không lấy được danh mục QIPEDC ({ex}); bỏ qua đối chiếu", file=sys.stderr)
        else:
            problems = check_against_catalog(entries, catalog)
            meta = {e.qipedc.id: {"gloss": e.gloss, **{k: catalog[e.qipedc.id].get(k) for k in ("word", "tl", "description")}}
                    for e in entries if e.qipedc.id in catalog}
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "references.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    n_new = n_mirror = 0
    for e in entries:
        ref = e.qipedc
        try:
            used = download([ref.video_url, f"{MIRROR_URL}/{ref.filename}"], args.out / "videos" / ref.filename)
        except OSError as ex:
            problems.append(str(ex))
            continue
        if used:
            n_new += 1
            n_mirror += used.startswith(MIRROR_URL)
            src = "SignConnect" if used.startswith(MIRROR_URL) else "QIPEDC"
            print(f"  + {ref.filename:12s} {e.gloss:10s} [{ref.region}] từ {src}")

    print(f"Xong: {n_new} video mới ({n_mirror} từ bản sao SignConnect), {len(entries)} gloss -> {args.out / 'videos'}")
    for p in problems:
        print(f"  ! {p}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
