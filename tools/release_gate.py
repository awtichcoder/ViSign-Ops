"""Cổng kiểm tra trước phát hành: chấm offline canary so với stable trên tập test CỐ ĐỊNH.

    python -m tools.release_gate                       # [versions.canary] trong releases.toml (kể cả khi enabled = false)
    python -m tools.release_gate --bundle <gói> --prompt v1 --schema v1     # chấm thử một bộ khác, vẫn ghi kết quả

Đạt: ghi giấy thông hành vào logs/release_gate/, sau đó `enabled = true` mới có tác dụng. Không đạt: mã thoát 1.
Điều kiện ở [gate] trong backend/resources/releases.toml; quy tắc áp dụng ở backend/release/gate.py.

1. Nhận dạng, chấm RIÊNG từng nguồn test (mọi nguồn phải đạt):
   - accuracy, macro-F1 trên cửa sổ 2,67 s cắt sẵn theo seed. QIPEDC là video mà gói hiện tại ĐÃ HỌC nên được tăng
     cường (xoay, co giãn, nhiễu MediaPipe, FPS thấp) bằng seed riêng; mẫu người thật (S01, Multi-VSL) giữ nguyên.
   - gloss phát nhầm trên luồng ký liên tục: nối các mẫu thành một luồng, chạy OnlineRecognizer như live, đếm gloss
     phát ra mà sai hoặc thừa, trên 100 từ.
2. Chỉ khi canary đổi prompt hoặc schema: pass schema LẦN ĐẦU trên bộ chuỗi gloss cố định (experiments/sequences/), mỗi
   chuỗi một lần gọi cho mỗi bên. MOCK_LLM=true thì kết quả chỉ dùng được cho máy chủ chạy mock.

Cổng KHÔNG đo độ trễ: độ trễ phụ thuộc tải thật, do ngưỡng rollback theo dõi.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import ROOT, Settings, get_settings
from backend.release import bundle_path, load_release_config
from backend.release.config import GateConfig, ReleaseConfig, VersionSpec
from backend.release.gate import GateRecord, GateStore, gate_subject, judge_gate, version_identity


def load_test_clips(source: str) -> list[Any]:
    """Mẫu test của một nguồn. Mẫu tự quay và Multi-VSL test không bao giờ vào train (training.data, có test)."""
    from training.data import load_clips

    if source == "qipedc":
        return load_clips(sources=("qipedc",))
    if source == "self_test":
        return load_clips(sources=("self",), split="test")
    if source == "multi_vsl_test":
        from data_collection.multi_vsl import OFFICIAL_SPLIT, signer_id

        test = {signer_id(s) for s in OFFICIAL_SPLIT["test"]}
        return [c for c in load_clips(sources=("multi_vsl",)) if c.signer in test]
    raise ValueError(source)


def restrict(clips: list[Any], stable_labels: list[str]) -> list[Any]:
    """Chỉ chấm trên từ mà stable có (không có từ mới trong stable thì không so được)."""
    return [c for c in clips if c.gloss in set(stable_labels)]


class TestSet:
    """Tập test dựng một lần, dùng chung cho mọi phiên bản: cùng cửa sổ, cùng luồng."""

    __test__ = False                                    # không phải lớp test của pytest

    def __init__(self, source: str, clips: list[Any], gate: GateConfig) -> None:
        from backend.vocab import load_vocab
        from training.data import AugmentConfig, build_set
        from training.latency import build_stream

        self.source, self.clips = source, clips
        self.labels = load_vocab().labels
        self.blank = len(self.labels)
        synthetic = source == "qipedc"
        self.x, self.y = build_set(clips, gate.windows_per_gloss, self.blank, np.random.default_rng(gate.seed),
                                   aug=AugmentConfig() if synthetic else None)
        self.raw, self.ts, self.signs, self.aspect = build_stream(
            clips, gate.stream_passes if synthetic else 1, np.random.default_rng(gate.seed + 1), augment=synthetic)

    def score(self, predictor: Any) -> dict[str, Any]:
        from backend.recognition.online import OnlineRecognizer
        from training.evaluate import evaluate
        from training.latency import score as score_stream

        index = {g: i for i, g in enumerate(self.labels)}
        to_vocab = np.array([index.get(g, self.blank) for g in predictor.labels])      # nhãn lạ / blank -> blank
        pred = np.concatenate([predictor.predict_proba(self.x[i: i + 256]).argmax(axis=1)
                               for i in range(0, len(self.x), 256)])
        rep = evaluate(self.y, to_vocab[pred], self.blank, labels=self.labels)
        rec = OnlineRecognizer(predictor, aspect=self.aspect)       # tham số cửa sổ trượt của chính gói
        emissions = []
        for frame, t in zip(self.raw, self.ts):
            p = rec.push(frame, int(round(t)))
            if p is not None:
                emissions.append((int(round(t)), index[p.gloss]))
        st = score_stream(self.signs, emissions, 0.0)
        false = st["emissions"] - round(st["recall"] * len(self.signs))
        return {"accuracy": rep["chung"]["accuracy"], "macro_f1": rep["chung"]["macro_f1"],
                "blank_recall": rep["blank_recall"], "false_per_100": 100 * false / len(self.signs),
                "stream_recall": st["recall"], "emissions": st["emissions"], "signs": len(self.signs),
                "windows": rep["n_windows"], "clips": len(self.clips), "signers": len({c.signer for c in self.clips})}


def first_pass_rate(client: Any, settings: Settings, spec: VersionSpec, gate: GateConfig) -> tuple[float, int]:
    """Pass schema lần đầu trên các chuỗi >= 2 gloss (câu 1 gloss không gọi LLM)."""
    from backend.compose.cache import TranslationCache
    from backend.compose.composer import SentenceComposer
    from backend.llm.client import LLMError
    from backend.validation_log import ValidationLogger
    from experiments.gloss_sequences import items, load

    comp = SentenceComposer(client, settings, cache=TranslationCache(0), max_retries=0, prompt_version=spec.prompt,
                            schema_version=spec.schema_,
                            logger=ValidationLogger(settings.release_gate_dir / "gate_validation.jsonl", stage="gate"))
    results = [comp.compose(items(r)) for r in load(ROOT / gate.sequences)["sequences"] if r["n"] >= 2]
    if any(r.error_counts()["call"] for r in results):      # lỗi mạng không phải lỗi của phiên bản: không chấm
        raise LLMError("gate", "có lần gọi LLM lỗi (mạng/HTTP), không chấm được cổng: chạy lại")
    return sum(bool(r.first_pass_ok) for r in results) / len(results), len(results)


def run_gate(settings: Settings, cfg: ReleaseConfig, client: Any = None, loader: Any = None,
             store: GateStore | None = None, verbose: bool = True) -> GateRecord:
    """Chấm cfg.versions["canary"] so với stable và lưu kết quả."""
    from backend.llm.client import LLMClient
    from backend.recognition.bundle import load_bundle

    spec_s, spec_c = cfg.versions["stable"], cfg.versions["canary"]
    dir_s, dir_c = bundle_path(settings, "stable", spec_s), bundle_path(settings, "canary", spec_c)
    id_s, id_c = version_identity(spec_s, dir_s), version_identity(spec_c, dir_c)
    client = client or LLMClient.from_settings(settings)
    load = loader or load_bundle
    stable, canary = load(dir_s), load(dir_c)
    res_s: dict[str, Any] = {}
    res_c: dict[str, Any] = {}
    sizes = {}
    for src in cfg.gate.test_sources:
        clips = restrict(load_test_clips(src), stable.labels)
        sizes[src] = len(clips)
        if not clips:
            if verbose:
                print(f"  nguồn test {src}: chưa có mẫu, bỏ qua")
            continue
        ts = TestSet(src, clips, cfg.gate)
        res_s[src], res_c[src] = ts.score(stable), ts.score(canary)
    fp = None
    details: dict[str, Any] = {"stable": res_s, "canary": res_c, "clips": sizes, "llm_backend": None}
    if id_c["prompt"] != id_s["prompt"] or id_c["schema"] != id_s["schema"]:
        (a, n), (b, _) = first_pass_rate(client, settings, spec_s, cfg.gate), first_pass_rate(client, settings, spec_c, cfg.gate)
        fp = (a, b)
        details.update(llm_backend=client.backend_kind, llm_model=client.model, first_pass_sequences=n)
    checks = judge_gate(cfg.gate, res_s, res_c, fp)
    rec = GateRecord(passed=all(c.passed for c in checks), checks=checks,
                     subject=gate_subject(id_s, id_c, cfg.gate, client.backend_kind),
                     versions={n: f"{p.config.version}+prompt-{v.prompt}+schema-{v.schema_}"
                               for n, p, v in (("stable", stable, spec_s), ("canary", canary, spec_c))}, details=details)
    (store or GateStore(settings.release_gate_dir)).save(spec_c, rec)
    return rec


def _v(rule: str, v: float | None) -> str:
    return "–" if v is None else f"{v:.1f}" if rule == "false_emission" else f"{v:.1%}"


def table(rec: GateRecord) -> list[str]:
    md = ["| điều kiện | nguồn test | stable | canary | giới hạn | kết quả |", "|---|---|---|---|---|---|"]
    for c in rec.checks:
        md.append(f"| {c.text} | {c.source or '–'} | {_v(c.rule, c.stable)} | {_v(c.rule, c.canary)} | "
                  f"{_v(c.rule, c.limit)} | {'đạt' if c.passed else '**KHÔNG ĐẠT**'} |")
    return md


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--prompt")
    ap.add_argument("--schema")
    args = ap.parse_args(argv)
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8")
    s = get_settings()
    cfg = load_release_config(s.release_config_path)
    base = cfg.versions.get("canary") or cfg.versions["stable"]
    new = {k: str(v) for k, v in (("bundle", args.bundle), ("prompt", args.prompt), ("schema", args.schema)) if v}
    cfg.versions["canary"] = VersionSpec.model_validate({**base.model_dump(by_alias=True), **new})
    rec = run_gate(s, cfg)
    print(f"stable: {rec.versions['stable']}\ncanary: {rec.versions['canary']}")
    print("\n".join(table(rec)))
    if rec.details["llm_backend"]:
        print(f"LLM: {rec.details['llm_backend']} ({rec.details['first_pass_sequences']} chuỗi)")
    print("ĐẠT: canary được phép bật" if rec.passed else f"KHÔNG ĐẠT: {rec.reason}")
    return 0 if rec.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
