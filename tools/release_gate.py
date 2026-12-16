"""Cổng kiểm tra trước phát hành: chấm offline canary so với stable trên tập test CỐ ĐỊNH.

    python -m tools.release_gate                       # [versions.canary] trong releases.toml (kể cả khi enabled = false)
    python -m tools.release_gate --bundle <gói> --prompt v1 --schema v1     # chấm thử một bộ khác, vẫn ghi kết quả

Đạt: ghi giấy thông hành vào logs/release_gate/, sau đó `enabled = true` mới có tác dụng. Không đạt: mã thoát 1.
Điều kiện ở [gate] trong backend/resources/releases.toml; quy tắc áp dụng ở backend/release/gate.py.

Mọi điều kiện là kiểm định KHÔNG THUA KÉM trên dữ liệu ghép cặp: chặn khi cận tin cậy 95% một phía của (canary - stable)
vượt biên theo chiều xấu. Cận tính bằng backend/release/noninferiority.py.

    python -m tools.release_gate --suggest-x           # khoảng tin cậy bootstrap của stable, để đặt lại biên X

1. Nhận dạng, chấm RIÊNG từng nguồn test (mọi nguồn phải đạt):
   - accuracy, macro-F1 trên cửa sổ 2,67 s cắt sẵn theo seed. QIPEDC là video mà gói hiện tại ĐÃ HỌC nên được tăng
     cường (xoay, co giãn, nhiễu MediaPipe, FPS thấp) bằng seed riêng; mẫu người thật (S01, Multi-VSL) giữ nguyên.
   - gloss phát nhầm trên luồng ký liên tục: nối các mẫu thành một luồng, chạy OnlineRecognizer như live, đếm gloss
     phát ra mà sai hoặc thừa, trên 100 từ.
2. Chỉ khi canary đổi prompt hoặc schema: pass schema LẦN ĐẦU trên `first_pass_n` chuỗi gloss cố định (bộ v2), mỗi
   chuỗi một lần gọi cho mỗi bên, hai lần gọi sát nhau để giờ cao điểm của endpoint không dồn vào một bên. MOCK_LLM=true thì kết quả chỉ dùng được cho máy chủ chạy mock.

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
from backend.release import noninferiority as ni
from backend.release.gate import GateRecord, GateStore, PairedScore, gate_subject, judge_gate, version_identity

LLM_WORKERS = 8             # LLM thật: số câu gọi song song khi chấm pass schema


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


def false_by_sign(signs: list[tuple[int, float, float]], emissions: list[tuple[int, int]]) -> np.ndarray:
    """Số gloss phát nhầm ở từng lượt ký: gloss đầu tiên sai, và mọi gloss phát thêm. Cùng quy tắc training.latency.score."""
    starts = np.array([a for _, a, _ in signs])
    out, first = np.zeros(len(signs), dtype=np.int64), np.ones(len(signs), dtype=bool)
    for t, k in emissions:
        i = int(np.searchsorted(starts, t, side="right")) - 1
        if i < 0:                                           # phát trước lượt ký đầu tiên
            out[0] += 1
            continue
        out[i] += not (first[i] and k == signs[i][0])
        first[i] = False
    return out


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
        win_src: list[int] = []
        sign_src: list[int] = []
        self.x, self.y = build_set(clips, gate.windows_per_gloss, self.blank, np.random.default_rng(gate.seed),
                                   aug=AugmentConfig() if synthetic else None, sources=win_src)
        self.raw, self.ts, self.signs, self.aspect = build_stream(
            clips, gate.stream_passes if synthetic else 1, np.random.default_rng(gate.seed + 1), augment=synthetic,
            sources=sign_src)
        self.window_clip, self.sign_clip = np.array(win_src), np.array(sign_src)

    def pair(self, stable: Any, canary: Any) -> tuple[PairedScore, dict[str, Any], dict[str, Any]]:
        """Chấm hai phiên bản trên cùng cửa sổ, cùng luồng -> (dữ liệu ghép cặp, tóm tắt stable, tóm tắt canary)."""
        s = self.score(stable)
        c = s if canary is stable else self.score(canary)
        pos = self.y != self.blank
        data = PairedScore(y=self.y[pos], pred={"stable": s["_pred"][pos], "canary": c["_pred"][pos]},
                           window_clip=self.window_clip[pos], false={"stable": s["_false"], "canary": c["_false"]},
                           sign_clip=self.sign_clip)
        s, c = ({k: v for k, v in r.items() if not k.startswith("_")} for r in (s, c))
        return data, s, c

    def score(self, predictor: Any) -> dict[str, Any]:
        from backend.recognition.online import OnlineRecognizer
        from training.evaluate import evaluate
        from training.latency import score as score_stream

        index = {g: i for i, g in enumerate(self.labels)}
        to_vocab = np.array([index.get(g, self.blank) for g in predictor.labels])      # nhãn lạ / blank -> blank
        pred = np.concatenate([predictor.predict_proba(self.x[i: i + 256]).argmax(axis=1)
                               for i in range(0, len(self.x), 256)])
        pred = to_vocab[pred]
        rep = evaluate(self.y, pred, self.blank, labels=self.labels)
        rec = OnlineRecognizer(predictor, aspect=self.aspect)       # tham số cửa sổ trượt của chính gói
        emissions = []
        for frame, t in zip(self.raw, self.ts):
            p = rec.push(frame, int(round(t)))
            if p is not None:
                emissions.append((int(round(t)), index[p.gloss]))
        st = score_stream(self.signs, emissions, 0.0)
        false = false_by_sign(self.signs, emissions)
        return {"_pred": pred, "_false": false, "accuracy": rep["chung"]["accuracy"], "macro_f1": rep["chung"]["macro_f1"],
                "blank_recall": rep["blank_recall"], "false_per_100": 100 * float(false.mean()),
                "stream_recall": st["recall"], "emissions": st["emissions"], "signs": len(self.signs),
                "windows": rep["n_windows"], "clips": len(self.clips), "signers": len({c.signer for c in self.clips})}


def first_pass_pairs(client: Any, settings: Settings, specs: dict[str, VersionSpec], gate: GateConfig,
                     workers: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """-> (stable, canary): pass schema lần đầu của từng chuỗi gloss, mỗi bên gọi LLM đúng một lần cho mỗi chuỗi."""
    from concurrent.futures import ThreadPoolExecutor

    from backend.compose.cache import TranslationCache
    from backend.compose.composer import SentenceComposer
    from backend.llm.client import LLMError
    from backend.validation_log import ValidationLogger
    from experiments.gloss_sequences import items, load

    rows = load(ROOT / gate.sequences)["sequences"][: gate.first_pass_n]
    if len(rows) < gate.first_pass_n or any(r["n"] < 2 for r in rows):
        raise ValueError(f"{gate.sequences}: cần {gate.first_pass_n} chuỗi >= 2 gloss")
    log = settings.release_gate_dir / "gate_validation.jsonl"
    comps = {n: SentenceComposer(client, settings, cache=TranslationCache(0), max_retries=0, prompt_version=v.prompt,
                                 schema_version=v.schema_, logger=ValidationLogger(log, stage="gate"))
             for n, v in specs.items()}

    def one(i: int) -> dict[str, bool]:
        out = {}
        for n in ("stable", "canary") if i % 2 == 0 else ("canary", "stable"):      # đổi bên gọi trước
            r = comps[n].compose(items(rows[i]))
            if r.error_counts()["call"]:        # lỗi mạng không phải lỗi của phiên bản: không chấm
                raise LLMError("gate", "có lần gọi LLM lỗi (mạng/HTTP), không chấm được cổng: chạy lại")
            out[n] = bool(r.first_pass_ok)
        return out

    if workers <= 1:
        res = [one(i) for i in range(len(rows))]
    else:
        with ThreadPoolExecutor(workers) as pool:
            futures = [pool.submit(one, i) for i in range(len(rows))]
            try:
                res = [f.result() for f in futures]
            except BaseException:               # một câu lỗi: hủy các câu chưa gọi, không tốn thêm token
                pool.shutdown(wait=False, cancel_futures=True)
                raise
    return np.array([r["stable"] for r in res]), np.array([r["canary"] for r in res])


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
    scores: dict[str, PairedScore] = {}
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
        scores[src], res_s[src], res_c[src] = TestSet(src, clips, cfg.gate).pair(stable, stable if dir_c == dir_s else canary)
    fp = None
    details: dict[str, Any] = {"stable": res_s, "canary": res_c, "clips": sizes, "llm_backend": None}
    if id_c["prompt"] != id_s["prompt"] or id_c["schema"] != id_s["schema"]:
        fp = first_pass_pairs(client, settings, {"stable": spec_s, "canary": spec_c}, cfg.gate,
                              LLM_WORKERS if client.backend_kind == "real" else 1)
        b, c, n = ni.paired_counts(*fp)
        details.update(llm_backend=client.backend_kind, llm_model=client.model, first_pass_sequences=n,
                       first_pass_discordant={"only_canary": b, "only_stable": c})
    checks = judge_gate(cfg.gate, scores, fp)
    rec = GateRecord(passed=all(c.passed for c in checks), checks=checks,
                     subject=gate_subject(id_s, id_c, cfg.gate, client.backend_kind),
                     versions={n: f"{p.config.version}+prompt-{v.prompt}+schema-{v.schema_}"
                               for n, p, v in (("stable", stable, spec_s), ("canary", canary, spec_c))}, details=details)
    (store or GateStore(settings.release_gate_dir)).save(spec_c, rec)
    return rec


def _pp(v: float | None, sign: bool = False) -> str:
    return "–" if v is None else f"{100 * v:{'+' if sign else ''}.1f}"


def suggest_x(settings: Settings, cfg: ReleaseConfig, loader: Any = None) -> list[str]:
    """Khoảng tin cậy 95% (hai phía) của accuracy stable, bootstrap theo video. X đề xuất = nửa bề rộng khoảng."""
    from backend.recognition.bundle import load_bundle

    stable = (loader or load_bundle)(bundle_path(settings, "stable", cfg.versions["stable"]))
    out = []
    for src in cfg.gate.test_sources:
        clips = restrict(load_test_clips(src), stable.labels)
        if not clips:
            out.append(f"{src}: chưa có mẫu")
            continue
        sc, _, _ = TestSet(src, clips, cfg.gate).pair(stable, stable)
        ok, k = sc.pred["stable"] == sc.y, int(sc.window_clip.max()) + 1
        w = ni.cluster_weights(k, cfg.gate.bootstrap, np.random.default_rng(cfg.gate.seed))
        acc = w @ ni.per_cluster_sum(ok, sc.window_clip, k) / (w @ np.bincount(sc.window_clip, minlength=k))
        lo, hi = np.quantile(acc, [0.025, 0.975])
        out.append(f"{src}: accuracy stable {ok.mean():.1%}, khoảng 95% {lo:.1%}–{hi:.1%} ({k} video) -> X = "
                   f"{100 * (hi - lo) / 2:.1f} điểm % (đang dùng {cfg.gate.max_drop_pp:g})")
        if hi - lo == 0:
            out.append("  bề rộng 0: stable đúng hết trên dữ liệu đã học, không dùng được để đặt X")
    return out


def table(rec: GateRecord) -> list[str]:
    md = ["| điều kiện | nguồn test | n | stable % | canary % | chênh (điểm) | cận 95% một phía | biên | kết quả |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in rec.checks:
        limit = "–" if c.margin is None else f"{'≤ +' if c.rule == 'false_emission' else '≥ −'}{100 * c.margin:g}"
        md.append(f"| {c.text} | {c.source or '–'} | {c.n or '–'} | {_pp(c.stable)} | {_pp(c.canary)} | {_pp(c.diff, True)} | "
                  f"{_pp(c.bound, True)} | {limit} | {'đạt' if c.passed else '**KHÔNG ĐẠT**'} |")
    return md


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--prompt")
    ap.add_argument("--schema")
    ap.add_argument("--suggest-x", action="store_true", help="in khoảng tin cậy của stable để đặt lại X, không chấm canary")
    args = ap.parse_args(argv)
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8")
    s = get_settings()
    cfg = load_release_config(s.release_config_path)
    if args.suggest_x:
        print("\n".join(suggest_x(s, cfg)))
        return 0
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
