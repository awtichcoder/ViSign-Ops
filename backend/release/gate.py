"""Cổng kiểm tra trước phát hành: một phiên bản chỉ được bật làm canary khi đã ĐẠT bài kiểm tra offline.

    python -m tools.release_gate            # chấm [versions.canary] so với stable, ghi kết quả vào logs/release_gate/

Module này chỉ có phần nhẹ, chạy trong máy chủ: so kết quả đã chấm với điều kiện (`judge_gate`), lưu và kiểm tra
"giấy thông hành" (`GateRecord`). Phần chấm (nạp tập test, chạy mô hình, gọi LLM) nằm ở tools/release_gate.py.

Giấy thông hành chỉ có giá trị cho ĐÚNG những gì đã chấm: nội dung hai gói mô hình, nội dung prompt, schema, điều kiện
của cổng, tập test và bộ chuỗi gloss. Đổi bất kỳ thứ gì thì phải chấm lại. Nếu canary đổi prompt/schema thì giấy chấm
bằng mock KHÔNG dùng được khi máy chủ chạy LLM thật, và ngược lại.
Chưa đạt hoặc chưa chấm: máy chủ vẫn chạy bình thường, 100% phiên vào stable, dashboard hiện lý do.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from backend.config import ROOT
from backend.release.config import GateConfig, ReleaseConfig, VersionSpec

DATA_RAW = ROOT / "data" / "raw"
# nguồn tập test -> thư mục trong data/raw
TEST_SOURCE_DIRS = {"qipedc": "qipedc", "self_test": "self_test", "multi_vsl_test": "multi_vsl"}


def _sha(*parts: bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(len(p).to_bytes(8, "big"))
        h.update(p)
    return h.hexdigest()[:16]


def version_identity(spec: VersionSpec, bundle_dir: Path) -> dict[str, str]:
    """Dấu vân tay NỘI DUNG (không chỉ tên) của một phiên bản. FileNotFoundError nếu gói không có."""
    from backend.compose.prompt import get_prompt
    from backend.schemas.translation import get_schema

    schema = json.dumps(get_schema(spec.schema_).model_json_schema(), sort_keys=True, ensure_ascii=False)
    prompt = get_prompt(spec.prompt).template
    return {"prompt": _sha(spec.prompt.encode(), prompt.encode("utf-8")),
            "schema": _sha(spec.schema_.encode(), schema.encode("utf-8")),
            "bundle": _sha((bundle_dir / "model.pt").read_bytes(), (bundle_dir / "bundle.json").read_bytes())}


def testset_id(sources: Iterable[str], root: Path = DATA_RAW) -> str:
    """Danh sách mẫu của tập test (đường dẫn + cỡ file): thêm/bớt mẫu thì id đổi."""
    rows = []
    for s in sources:
        base = root / TEST_SOURCE_DIRS[s]
        rows += [f"{s}/{p.relative_to(base).as_posix()}:{p.stat().st_size}" for p in base.glob("*/*.npy")]
    return _sha("\n".join(sorted(rows)).encode("utf-8"))


def gate_subject(stable: dict[str, str], canary: dict[str, str], gate: GateConfig, llm_backend: str,
                 data_root: Path = DATA_RAW, root: Path = ROOT) -> dict[str, Any]:
    """Những gì giấy thông hành xác nhận. `llm` chỉ có khi canary đổi prompt/schema (khi đó cổng có gọi LLM)."""
    text_changed = canary["prompt"] != stable["prompt"] or canary["schema"] != stable["schema"]
    seq = root / gate.sequences
    return {"stable": stable, "canary": canary, "gate": _sha(gate.model_dump_json().encode("utf-8")),
            "testset": testset_id(gate.test_sources, data_root),
            "sequences": _sha(seq.read_bytes().replace(b"\r\n", b"\n")) if text_changed and seq.exists() else None,
            "llm": llm_backend if text_changed else None}


class GateCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule: str
    text: str
    stable: float | None
    canary: float | None
    limit: float | None
    passed: bool
    source: str | None = None           # nguồn test (mỗi nguồn chấm riêng)


class GateRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ts: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    passed: bool
    checks: list[GateCheck]
    subject: dict[str, Any]
    versions: dict[str, str]
    details: dict[str, Any] = Field(default_factory=dict)

    @property
    def reason(self) -> str:
        bad = [c for c in self.checks if not c.passed]
        return "; ".join(f"{c.rule}{f' [{c.source}]' if c.source else ''}: canary {_f(c.canary)} so với stable "
                         f"{_f(c.stable)} (giới hạn {_f(c.limit)})" for c in bad)


def _f(v: float | None) -> str:
    return "-" if v is None else f"{v:.3f}"


def judge_gate(gate: GateConfig, stable: dict[str, dict[str, Any]], canary: dict[str, dict[str, Any]],
               first_pass: tuple[float, float] | None) -> list[GateCheck]:
    """stable/canary: {nguồn test: {"accuracy", "macro_f1", "false_per_100"}}. first_pass = (stable, canary), None nếu
    canary không đổi prompt/schema. Mọi nguồn test đều phải đạt."""
    out: list[GateCheck] = []
    eps = 1e-9
    for src, st in stable.items():
        ca = canary[src]
        for rule, label in (("accuracy", "accuracy"), ("macro_f1", "macro-F1")):
            lim = st[rule] - gate.max_drop_pp / 100
            out.append(GateCheck(rule=rule, source=src, stable=st[rule], canary=ca[rule], limit=lim,
                                 passed=ca[rule] >= lim - eps,
                                 text=f"{label} không thấp hơn stable quá {gate.max_drop_pp:g} điểm %"))
        lim = st["false_per_100"] + gate.max_false_emission_increase
        out.append(GateCheck(rule="false_emission", source=src, stable=st["false_per_100"], canary=ca["false_per_100"],
                             limit=lim, passed=ca["false_per_100"] <= lim + eps,
                             text="số gloss phát nhầm trên 100 từ của luồng ký liên tục không cao hơn stable"))
    if not stable:
        out.append(GateCheck(rule="testset", text="tập test phải có mẫu", stable=None, canary=None, limit=None, passed=False))
    if first_pass is not None:
        lim = first_pass[0] - gate.max_first_pass_drop_pp / 100
        out.append(GateCheck(rule="first_pass", stable=first_pass[0], canary=first_pass[1], limit=lim,
                             passed=first_pass[1] >= lim - eps,
                             text="pass schema lần đầu trên bộ chuỗi gloss cố định không thấp hơn stable"))
    return out


class GateStore:
    """logs/release_gate/<vân tay cấu hình canary>.json (bản mới nhất) + history.jsonl (mọi lần chấm)."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def path(self, spec: VersionSpec) -> Path:
        return self.folder / f"{spec.fingerprint()}.json"

    def save(self, spec: VersionSpec, rec: GateRecord) -> Path:
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path(spec).write_text(rec.model_dump_json(indent=1), encoding="utf-8")
        with (self.folder / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(rec.model_dump_json() + "\n")
        return self.path(spec)

    def load(self, spec: VersionSpec) -> GateRecord | None:
        try:
            return GateRecord.model_validate_json(self.path(spec).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None


class GateStatus(BaseModel):
    """`allowed` = canary được phép nhận phiên. Đưa vào /api/release để dashboard hiện lý do."""

    allowed: bool
    reason: str
    record: GateRecord | None = None


HOW = "chạy `python -m tools.release_gate`"


def gate_status(cfg: ReleaseConfig, stable_dir: Path, canary_dir: Path, store: GateStore, llm_backend: str,
                data_root: Path = DATA_RAW) -> GateStatus:
    spec = cfg.versions["canary"]
    try:
        subject = gate_subject(version_identity(cfg.versions["stable"], stable_dir), version_identity(spec, canary_dir),
                               cfg.gate, llm_backend, data_root)
    except FileNotFoundError as e:
        return GateStatus(allowed=False, reason=f"không đọc được gói mô hình: {Path(str(e.filename)).name}")
    rec = store.load(spec)
    if rec is None:
        return GateStatus(allowed=False, reason=f"chưa qua cổng phát hành: {HOW}")
    changed = [k for k in subject if rec.subject.get(k) != subject[k]]
    if changed:
        names = {"stable": "stable", "canary": "canary", "gate": "điều kiện cổng", "testset": "tập test",
                 "sequences": "bộ chuỗi gloss", "llm": "loại LLM (mock/thật)"}
        return GateStatus(allowed=False, record=rec, reason="kết quả cổng đã cũ, đã đổi: "
                          + ", ".join(names[k] for k in changed) + f". Cần chấm lại: {HOW}")
    if not rec.passed:
        return GateStatus(allowed=False, record=rec, reason=f"KHÔNG ĐẠT cổng phát hành: {rec.reason}")
    return GateStatus(allowed=True, record=rec, reason="đạt cổng phát hành")


__all__ = ["GateCheck", "GateRecord", "GateStatus", "GateStore", "gate_status", "gate_subject", "judge_gate",
           "testset_id", "version_identity"]
