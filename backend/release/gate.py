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
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from backend.config import ROOT
from backend.release import noninferiority as ni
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
    return {"stable": stable, "canary": canary, "gate": _sha(gate.criteria().encode("utf-8")),
            "testset": testset_id(gate.test_sources, data_root),
            "sequences": _sha(seq.read_bytes().replace(b"\r\n", b"\n")) if text_changed and seq.exists() else None,
            "llm": llm_backend if text_changed else None}


class GateCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule: str
    text: str
    stable: float | None
    canary: float | None
    diff: float | None = None           # canary - stable
    bound: float | None = None          # cận một phía của diff theo chiều xấu (dưới: tỷ lệ; trên: phát nhầm)
    margin: float | None = None         # biên không thua kém (dương)
    n: int | None = None                # số đơn vị ghép cặp: cửa sổ, lượt ký hoặc câu
    passed: bool
    source: str | None = None           # nguồn test (mỗi nguồn chấm riêng)


class GateRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ts: str = Field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    passed: bool
    checks: list[GateCheck]
    subject: dict[str, Any]
    versions: dict[str, str]
    details: dict[str, Any] = Field(default_factory=dict)

    @property
    def reason(self) -> str:
        bad = [c for c in self.checks if not c.passed]
        return "; ".join(f"{c.rule}{f' [{c.source}]' if c.source else ''}: "
                         + (c.text if c.bound is None else
                            f"canary {_f(c.canary)}% so với stable {_f(c.stable)}%, cận {_f(c.bound, True)} điểm, vượt biên "
                            f"{_f(c.margin)}") for c in bad)


def _f(v: float | None, sign: bool = False) -> str:
    return "-" if v is None else f"{100 * v:{'+' if sign else ''}.1f}"


@dataclass
class PairedScore:
    """Kết quả chấm hai phiên bản trên CÙNG một nguồn test. `*_clip`: chỉ số video nguồn của từng đơn vị (cụm)."""

    y: np.ndarray                       # nhãn đúng của từng cửa sổ (chỉ cửa sổ có ký)
    pred: dict[str, np.ndarray]         # "stable" | "canary" -> nhãn dự đoán
    window_clip: np.ndarray
    false: dict[str, np.ndarray]        # số gloss phát nhầm ở từng lượt ký của luồng liên tục
    sign_clip: np.ndarray


def _paired_check(gate: GateConfig, stable: np.ndarray, canary: np.ndarray, clip: np.ndarray | None, margin: float,
                  higher_is_better: bool, **info: Any) -> GateCheck:
    """Hiệu ghép cặp của một tỷ lệ (hoặc số đếm mỗi đơn vị), cận bất lợi hơn giữa Tango và bootstrap theo video."""
    b, c, n = ni.paired_counts(stable > 0, canary > 0)
    lows, highs = [ni.tango_lower(b, c, n, gate.confidence)], [ni.tango_upper(b, c, n, gate.confidence)]
    d = canary.astype(float) - stable.astype(float)
    if clip is not None and (k := int(clip.max()) + 1) > 1:
        w = ni.cluster_weights(k, gate.bootstrap, np.random.default_rng(gate.seed))
        lo, hi = ni.cluster_bounds(w @ ni.per_cluster_sum(d, clip, k) / np.maximum(w @ np.bincount(clip, minlength=k), 1e-12),
                                   gate.confidence)
        lows.append(lo), highs.append(hi)
    bound = min(lows) if higher_is_better else max(highs)
    return GateCheck(stable=float(stable.mean()), canary=float(canary.mean()), diff=float(d.mean()), bound=bound,
                     margin=margin, n=n, passed=bound >= -margin if higher_is_better else bound <= margin, **info)


def judge_gate(gate: GateConfig, scores: dict[str, PairedScore],
               first_pass: tuple[np.ndarray, np.ndarray] | None) -> list[GateCheck]:
    """scores: {nguồn test: kết quả ghép cặp}. first_pass = (stable, canary), đúng/sai của từng chuỗi gloss; None nếu
    canary không đổi prompt/schema. Mọi nguồn test đều phải đạt."""
    out: list[GateCheck] = []
    x = gate.max_drop_pp / 100
    for src, sc in scores.items():
        s, c = sc.pred["stable"], sc.pred["canary"]
        out.append(_paired_check(gate, s == sc.y, c == sc.y, sc.window_clip, x, True, rule="accuracy", source=src,
                                 text=f"accuracy không thua stable quá {gate.max_drop_pp:g} điểm %"))
        k = int(sc.window_clip.max()) + 1
        one = np.ones((1, k))
        fs, fc = (float(ni.macro_f1_by_weight(sc.y, p, sc.window_clip, one)[0]) for p in (s, c))
        bound = fc - fs
        if k > 1:                       # macro-F1 không phải tỷ lệ trên từng đơn vị: chỉ có bootstrap theo video
            w = ni.cluster_weights(k, gate.bootstrap, np.random.default_rng(gate.seed))
            bound = ni.cluster_bounds(ni.macro_f1_by_weight(sc.y, c, sc.window_clip, w)
                                      - ni.macro_f1_by_weight(sc.y, s, sc.window_clip, w), gate.confidence)[0]
        out.append(GateCheck(rule="macro_f1", source=src, stable=fs, canary=fc, diff=fc - fs, bound=bound, margin=x,
                             n=len(sc.y), passed=bound >= -x, text=f"macro-F1 không thua stable quá {gate.max_drop_pp:g} điểm %"))
        out.append(_paired_check(gate, sc.false["stable"], sc.false["canary"], sc.sign_clip,
                                 gate.false_emission_margin_pp / 100, False, rule="false_emission", source=src,
                                 text=f"gloss phát nhầm trên 100 từ không tăng quá {gate.false_emission_margin_pp:g}"))
    if not scores:
        out.append(GateCheck(rule="testset", text="tập test phải có mẫu", stable=None, canary=None, passed=False))
    if first_pass is not None:
        out.append(_paired_check(gate, np.asarray(first_pass[0]), np.asarray(first_pass[1]), None, gate.first_pass_margin_pp / 100,
                                 True, rule="first_pass",
                                 text=f"pass schema lần đầu không thua stable quá {gate.first_pass_margin_pp:g} điểm %"))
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


__all__ = ["GateCheck", "GateRecord", "GateStatus", "GateStore", "PairedScore", "gate_status", "gate_subject", "judge_gate",
           "testset_id", "version_identity"]
