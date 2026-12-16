"""Kiểm tra máy trước khi chạy GĐ7 thật: thiếu gì thì báo, không gọi LLM, không in khóa.

    python -m tools.gd7_preflight              # kiểm tra cho cả A, B, C
    python -m tools.gd7_preflight --for a      # chỉ những gì thí nghiệm A cần (a, b, c; có thể ghép: --for a,b)

Mỗi dòng là một điều kiện, kèm cách sửa khi chưa đạt. Mã thoát 0 khi mọi điều kiện của thí nghiệm đã chọn đều đạt,
1 khi còn thiếu. Không kiểm tra endpoint có trả lời không (việc đó tốn một lần gọi): chạy `python -m backend.llm_ping`.

| điều kiện | A | B | C |
|---|---|---|---|
| Python >= 3.11, đủ thư viện | ✓ | ✓ | ✓ |
| `.env` có endpoint, `MOCK_LLM=false` | ✓ | ✓ | ✓ |
| giá của model (`LLM_PRICE_*` hoặc bảng giá), cần cho `--budget-usd` | ✓ | ✓ | ✓ |
| bộ chuỗi gloss v1, v2 khớp code (`gloss_sequences --check`) | ✓ | ✓ | ✓ |
| gói nhận dạng stable (`models/recognizer/<gói>/bundle.json`) | | ✓ | ✓ |
| keypoint 30 video QIPEDC (`data/raw/qipedc/`) | | ✓ | |
| video QIPEDC (`data/external/qipedc/videos/`) | | | ✓ |
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.config import ROOT

EXPERIMENTS = ("a", "b", "c")
MIN_PYTHON = (3, 11)
# module -> file requirements chứa nó
MODULES = {
    "pydantic": "data_collection", "numpy": "data_collection", "cv2": "data_collection", "mediapipe": "data_collection",
    "pydantic_settings": "backend", "openai": "backend", "fastapi": "backend", "uvicorn": "backend", "httpx": "backend",
    "opentelemetry.sdk": "backend", "torch": "training", "matplotlib": "training",
}


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    fix: str = ""
    needed_by: tuple[str, ...] = EXPERIMENTS


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)

    def add(self, *a: Any, **kw: Any) -> None:
        self.checks.append(Check(*a, **kw))

    def relevant(self, wanted: set[str]) -> list[Check]:
        return [c for c in self.checks if wanted & set(c.needed_by)]

    def ok(self, wanted: set[str]) -> bool:
        return all(c.ok for c in self.relevant(wanted))


def check_python(rep: Report, version: tuple[int, ...] = tuple(sys.version_info[:3])) -> None:
    rep.add("Python", tuple(version[:2]) >= MIN_PYTHON, ".".join(map(str, version)),
            f"cần Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} trở lên")


def check_modules(rep: Report, find: Any = importlib.util.find_spec) -> None:
    missing: dict[str, list[str]] = {}
    for mod, req in MODULES.items():
        try:
            found = find(mod) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            missing.setdefault(req, []).append(mod)
    fix = "; ".join(f"pip install -r {req}/requirements.txt" for req in missing)
    rep.add("Thư viện", not missing, "đủ" if not missing else "thiếu " + ", ".join(m for ms in missing.values() for m in ms),
            fix)


def check_env(rep: Report, root: Path, settings: Any) -> None:
    env = root / ".env"
    rep.add(".env", env.is_file(), "có" if env.is_file() else "chưa có", "copy .env.example .env rồi điền endpoint")
    missing = [n for n, v in (("OPENAI_BASE_URL", settings.openai_base_url), ("OPENAI_API_KEY", settings.openai_api_key),
                              ("OPENAI_MODEL", settings.openai_model)) if not v]
    # chỉ in tên biến, KHÔNG in giá trị
    rep.add("Endpoint LLM", not missing, "đủ 3 biến" if not missing else "thiếu " + ", ".join(missing),
            "điền OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL trong .env, rồi chạy python -m backend.llm_ping")
    rep.add("MOCK_LLM", not settings.mock_llm, "false" if not settings.mock_llm else "true (chế độ giả lập)",
            "đặt MOCK_LLM=false trong .env sau khi python -m backend.llm_ping thành công")


def check_sequences(rep: Report) -> None:
    """v1 (thí nghiệm A, B) và v2 (cổng phát hành của C) phải khớp code sinh, như `gloss_sequences --check`."""
    try:
        from experiments.gloss_sequences import GATE_PATH, PATH, build, build_gate, dumps

        bad = [path.name for path, make in ((PATH, build), (GATE_PATH, build_gate))
               if not (path.is_file() and path.read_text(encoding="utf-8") == dumps(make()))]
        ok = not bad
        detail = "v1, v2 khớp" if ok else f"KHÔNG khớp code: {', '.join(bad)}"
    except Exception as e:  # noqa: BLE001 — thiếu file, thiếu thư viện: báo trong bảng thay vì dừng
        ok, detail = False, f"lỗi: {type(e).__name__}: {e}"[:160]
    rep.add("Bộ chuỗi gloss", ok, detail, "python -m experiments.gloss_sequences --check (không tự ghi đè file)")


def check_price(rep: Report, settings: Any) -> None:
    """LLM thật cần giá của model: script dừng trước lần gọi làm vượt --budget-usd, không có giá thì không tính được."""
    try:
        from backend.observability.config import load_monitoring_config, resolve_price

        path = getattr(settings, "monitoring_config_path", ROOT / "backend" / "resources" / "monitoring.toml")
        _, src = resolve_price(load_monitoring_config(path).pricing, str(settings.openai_model),
                               getattr(settings, "llm_price_input_per_1m", 0.0), getattr(settings, "llm_price_output_per_1m", 0.0))
        ok = src != "unknown"
        detail = {"env": "LLM_PRICE_* trong .env", "table": "bảng giá trong monitoring.toml"}.get(src, "chưa có giá của model")
    except Exception as e:  # noqa: BLE001
        ok, detail = False, f"lỗi: {type(e).__name__}: {e}"[:160]
    rep.add("Giá model", ok, detail, "đặt LLM_PRICE_INPUT_PER_1M, LLM_PRICE_OUTPUT_PER_1M (USD mỗi 1 triệu token) trong .env "
            "theo giá của endpoint")


def check_bundle(rep: Report, settings: Any) -> None:
    try:
        from backend.release import bundle_path, load_release_config

        spec = load_release_config(settings.release_config_path).versions["stable"]
        bundle = bundle_path(settings, "stable", spec)
        ok = (bundle / "bundle.json").is_file()
        detail = f"{_rel(bundle)}" + ("" if ok else " (thiếu bundle.json)")
    except Exception as e:  # noqa: BLE001 — releases.toml sai: báo trong bảng thay vì dừng
        ok, detail = False, f"lỗi: {type(e).__name__}: {e}"[:160]
    rep.add("Gói nhận dạng stable", ok, detail,
            "chép thư mục gói vào models/recognizer/ (hoặc đặt LIVE_BUNDLE trong .env); "
            "chưa có thì huấn luyện lại: python -m training.train", needed_by=("b", "c"))


def check_qipedc(rep: Report, root: Path) -> None:
    from backend.vocab import load_vocab

    entries = [e for e in load_vocab().with_qipedc if e.qipedc is not None]
    raw = root / "data" / "raw" / "qipedc"
    have_npy = sum(1 for e in entries if any(raw.glob(f"*/{e.qipedc.id}.npy")))  # type: ignore[union-attr]
    rep.add("Keypoint QIPEDC", have_npy == len(entries), f"{have_npy}/{len(entries)} video đã trích keypoint",
            "python -m data_collection.download_references; python -m data_collection.extract_videos", needed_by=("b",))
    videos = root / "data" / "external" / "qipedc" / "videos"
    have_mp4 = sum(1 for e in entries if (videos / e.qipedc.filename).is_file())  # type: ignore[union-attr]
    rep.add("Video QIPEDC", have_mp4 == len(entries), f"{have_mp4}/{len(entries)} video",
            "python -m data_collection.download_references", needed_by=("c",))


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def run(root: Path = ROOT, settings: Any = None) -> Report:
    rep = Report()
    check_python(rep)
    check_modules(rep)
    if settings is None:
        try:
            from backend.config import Settings

            settings = Settings()
        except Exception as e:  # noqa: BLE001 — .env sai định dạng; hide_input_in_errors nên không lộ giá trị
            rep.add("Đọc .env", False, f"lỗi: {type(e).__name__}"[:160], "sửa .env theo .env.example")
            return rep
    check_env(rep, root, settings)
    check_price(rep, settings)
    check_sequences(rep)
    check_bundle(rep, settings)
    check_qipedc(rep, root)
    return rep


def parse_for(value: str) -> set[str]:
    wanted = {x.strip().lower() for x in value.split(",") if x.strip()}
    if "all" in wanted:
        return set(EXPERIMENTS)
    bad = wanted - set(EXPERIMENTS)
    if bad or not wanted:
        raise argparse.ArgumentTypeError(f"--for nhận a, b, c hoặc all (có thể ghép bằng dấu phẩy), không nhận {sorted(bad)}")
    return wanted


def format_report(rep: Report, wanted: set[str]) -> str:
    lines = [f"Kiểm tra trước GĐ7 cho thí nghiệm {', '.join(sorted(x.upper() for x in wanted))}:", ""]
    for c in rep.relevant(wanted):
        lines.append(f"  {'✅' if c.ok else '❌'} {c.name}: {c.detail}")
        if not c.ok and c.fix:
            lines.append(f"       cách sửa: {c.fix}")
    lines.append("")
    if rep.ok(wanted):
        lines.append("Đủ điều kiện. Tiếp theo: python -m experiments.estimate, rồi chạy thử theo docs/gd7/README.md §6.")
    else:
        lines.append("Chưa đủ điều kiện: sửa các dòng ❌ rồi chạy lại lệnh này.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--for", dest="wanted", type=parse_for, default=set(EXPERIMENTS),
                    help="thí nghiệm cần kiểm tra: a, b, c hoặc all (mặc định), ghép bằng dấu phẩy")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    rep = run()
    print(format_report(rep, args.wanted))
    return 0 if rep.ok(args.wanted) else 1


if __name__ == "__main__":
    raise SystemExit(main())
