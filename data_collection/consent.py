"""Sổ đăng ký người tham gia (chỉ mã giả danh, KHÔNG lưu tên thật).

Phiếu đồng ý bản giấy (docs/consent_form_vi.md) giữ riêng, ngoài repo.
record.py từ chối quay nếu signer_id chưa có trong sổ với consent = yes.

    python -m data_collection.consent add --signer S01 --handedness right
    python -m data_collection.consent list
    python -m data_collection.consent withdraw --signer S01   # xoá toàn bộ mẫu của S01
"""

from __future__ import annotations

import argparse
import csv
import re
from datetime import date
from pathlib import Path

from data_collection.sample_io import DATA_RAW, delete_sample, iter_samples, load_sample

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "data" / "consent" / "signers.csv"
FIELDS = ["signer_id", "consent", "consent_date", "form_version", "handedness", "withdrawn_date"]
SIGNER_RE = re.compile(r"^S\d{2,3}$")
FORM_VERSION = "1.0"


def read_registry(path: Path = REGISTRY) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        return {row["signer_id"]: row for row in csv.DictReader(f)}


def write_registry(rows: dict[str, dict[str, str]], path: Path = REGISTRY) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for sid in sorted(rows):
            w.writerow({k: rows[sid].get(k, "") for k in FIELDS})


def has_consent(signer_id: str, path: Path = REGISTRY) -> bool:
    row = read_registry(path).get(signer_id)
    return bool(row and row["consent"] == "yes" and not row.get("withdrawn_date"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="đăng ký người tham gia đã ký phiếu đồng ý")
    a.add_argument("--signer", required=True, help="mã giả danh dạng S01, S02…")
    a.add_argument("--handedness", choices=["right", "left"], default="right")
    a.add_argument("--yes", action="store_true", help="xác nhận đã có phiếu đồng ý (bỏ qua câu hỏi)")
    sub.add_parser("list", help="liệt kê người tham gia")
    w = sub.add_parser("withdraw", help="rút đồng ý: xoá mọi mẫu của người này")
    w.add_argument("--signer", required=True)
    w.add_argument("--yes", action="store_true")
    args = ap.parse_args(argv)

    rows = read_registry()
    if args.cmd == "list":
        for sid, r in sorted(rows.items()):
            n = sum(1 for p in iter_samples(DATA_RAW, "self") if p.name.startswith(sid + "_"))
            status = "ĐÃ RÚT" if r.get("withdrawn_date") else r["consent"]
            print(f"{sid}  consent={status:6s}  ngày={r['consent_date']}  tay={r['handedness']:5s}  mẫu={n}")
        return 0

    if not SIGNER_RE.match(args.signer):
        ap.error("signer_id phải dạng S01..S999 (mã giả danh, không dùng tên thật)")

    if args.cmd == "add":
        if not args.yes:
            ans = input(f"{args.signer} đã đọc và KÝ phiếu đồng ý (docs/consent_form_vi.md)? [y/N] ")
            if ans.strip().lower() not in ("y", "yes", "c", "co", "có"):
                print("Huỷ — chưa có đồng ý thì không được quay.")
                return 1
        rows[args.signer] = {
            "signer_id": args.signer, "consent": "yes", "consent_date": date.today().isoformat(),
            "form_version": FORM_VERSION, "handedness": args.handedness, "withdrawn_date": "",
        }
        write_registry(rows)
        print(f"Đã đăng ký {args.signer}.")
        return 0

    # withdraw
    if args.signer not in rows:
        print(f"{args.signer} không có trong sổ.")
        return 1
    targets = [p for p in iter_samples(DATA_RAW) if load_sample(p)[1].signer_id == args.signer]
    if not args.yes:
        ans = input(f"Xoá vĩnh viễn {len(targets)} mẫu của {args.signer}? [y/N] ")
        if ans.strip().lower() not in ("y", "yes"):
            print("Huỷ.")
            return 1
    for p in targets:
        delete_sample(p)
    rows[args.signer].update(consent="no", withdrawn_date=date.today().isoformat())
    write_registry(rows)
    print(f"Đã xoá {len(targets)} mẫu và ghi nhận {args.signer} rút đồng ý.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
