"""A/A cho CỔNG phát hành (mock, seed mới) và tính cỡ mẫu cho các biên không thua kém.

    python -m tools.gate_aa            # -> docs/gd7/gate_aa.md + gate_aa.json (không gọi LLM thật)

1. Cổng đầy đủ, canary = stable (cùng gói, prompt cùng nội dung nhưng khác tên để phần LLM cũng được chấm), nhiều seed mới.
2. Phần pass schema, đi đúng đường ghép câu thật, LLM mock có tỷ lệ lỗi lần đầu p NHƯ NHAU ở hai bên, nhiều lần lặp.
3. Mô phỏng số (cùng hàm tính cận): tỷ lệ chặn nhầm theo cỡ mẫu, biên và p; tỷ lệ bắt đúng khi canary kém thật.

Phần nhận dạng của A/A luôn cho hiệu đúng bằng 0 vì cùng một mô hình tất định chấm trên cùng dữ liệu: "0% chặn nhầm" ở đó là
hệ quả của cách dựng, không phải bằng chứng. Phần 3 cho biết điều gì xảy ra với hai mô hình KHÁC nhau nhưng tốt như nhau.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
import time
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from backend.compose.prompt import SYSTEM_PROMPT_TEMPLATE, PromptSpec, register_prompt
from backend.config import ROOT, Settings, get_settings
from backend.llm.client import LLMClient
from backend.llm.mock import MockBackend
from backend.release import load_release_config
from backend.release import noninferiority as ni
from backend.release.config import VersionSpec
from backend.release.gate import GateStore, judge_gate
from tools.release_gate import first_pass_pairs, run_gate

OUT = ROOT / "docs" / "gd7"
AA_PROMPT = "v1-aa"                         # cùng nội dung v1, khác tên
FULL_SEEDS = range(8001, 8006)              # GĐ6 dùng 0-999, thí nghiệm C dùng 7001-7003
REP_SEED, SIM_SEED = 8100, 8200
RATES = (0.0, 0.02, 0.05, 0.10, 0.20)       # tỷ lệ lần đầu sai, như nhau ở hai bên
SIZES = (200, 300, 600, 1200)


class FlakyMock(MockBackend):
    """Lần thử nào cũng sai định dạng với xác suất p, không phụ thuộc prompt."""

    def __init__(self, p: float, seed: int) -> None:
        super().__init__()
        self.p, self.rng = p, random.Random(seed)
        self._bad = [MockBackend(faults=[f]) for f in ("bad_json", "missing_field", "wrong_gloss")]

    def complete(self, messages: Any, **kw: Any) -> Any:
        self.calls += 1
        if self.rng.random() < self.p:
            return self.rng.choice(self._bad).complete(messages, **kw)
        res = MockBackend().complete(messages, **kw)
        return res


@cache
def lower(b: int, c: int, n: int, confidence: float = 0.95) -> float:
    return ni.tango_lower(b, c, n, confidence)


def simulate(n: int, p_stable: float, p_canary: float, shared: float, reps: int, rng: np.random.Generator
             ) -> tuple[np.ndarray, np.ndarray]:
    """-> (b, c) của từng lần lặp. p_*: tỷ lệ SAI. shared: phần lỗi do câu khó, hai bên cùng sai trên cùng câu."""
    hard = shared * min(p_stable, p_canary)
    qs, qc = (p_stable - hard) / (1 - hard), (p_canary - hard) / (1 - hard)
    only_canary_ok, only_stable_ok = (1 - hard) * qs * (1 - qc), (1 - hard) * qc * (1 - qs)
    k = rng.multinomial(n, [only_canary_ok, only_stable_ok, 1 - only_canary_ok - only_stable_ok], size=reps)
    return k[:, 0], k[:, 1]


def block_rate(n: int, p_stable: float, p_canary: float, margin: float, shared: float, reps: int, rng: np.random.Generator) -> float:
    b, c = simulate(n, p_stable, p_canary, shared, reps, rng)
    return float(np.mean([lower(int(x), int(y), n) < -margin for x, y in zip(b, c)]))


def needed(p: float, margin: float, shared: float, target: float, rng: np.random.Generator, reps: int = 4000) -> int | None:
    """Số chuỗi nhỏ nhất (bước 50) để chặn nhầm <= target khi hai bên cùng sai p."""
    lo, hi = 1, 80                              # x 50
    if block_rate(hi * 50, p, p, margin, shared, reps, rng) > target:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if block_rate(mid * 50, p, p, margin, shared, reps, rng) <= target:
            hi = mid
        else:
            lo = mid + 1
    return lo * 50


def flaky(s: Settings, p: float, seed: int) -> LLMClient:
    return LLMClient(FlakyMock(p, seed), s)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=200, help="số lần lặp phần 2")
    ap.add_argument("--sims", type=int, default=20000, help="số lần mô phỏng mỗi ô ở phần 3")
    ap.add_argument("--full", type=int, default=len(FULL_SEEDS), help="số seed của phần 1")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    register_prompt(PromptSpec(AA_PROMPT, SYSTEM_PROMPT_TEMPLATE))
    base = load_release_config(get_settings().release_config_path)
    stable = base.versions["stable"]
    base.versions["canary"] = VersionSpec.model_validate({**stable.model_dump(by_alias=True), "prompt": AA_PROMPT})
    g = base.gate
    with tempfile.TemporaryDirectory(prefix="visign_gate_aa_") as tmp:
        s = get_settings().model_copy(update={"mock_llm": True, "release_gate_dir": Path(tmp)})
        full = []
        for seed in list(FULL_SEEDS)[: args.full]:
            cfg = base.model_copy(deep=True)
            cfg.gate.seed = seed
            rec = run_gate(s, cfg, client=flaky(s, 0.05, seed), store=GateStore(Path(tmp)), verbose=False)
            full.append({"seed": seed, "passed": rec.passed, "reason": rec.reason or None,
                         "checks": [c.model_dump(exclude={"text"}) for c in rec.checks]})
            print(f"  cổng đầy đủ, seed {seed}: {'đạt' if rec.passed else 'CHẶN ' + rec.reason}", flush=True)
        path = []
        specs = {"stable": stable, "canary": base.versions["canary"]}
        for j, p in enumerate(RATES):
            blocked = 0
            for r in range(args.reps):
                fp = first_pass_pairs(flaky(s, p, REP_SEED * 1000 + j * 10_000 + r), s, specs, g)
                blocked += not next(c for c in judge_gate(g, {}, fp) if c.rule == "first_pass").passed
            path.append({"p": p, "blocked": blocked, "reps": args.reps})
            print(f"  pass schema, p = {p:.0%}: chặn nhầm {blocked}/{args.reps}", flush=True)
    rng = np.random.default_rng(SIM_SEED)
    m = g.first_pass_margin_pp / 100
    sim = [{"p": p, "shared": h, "margin": mg, "n": n, "blocked": block_rate(n, p, p, mg, h, args.sims, rng)}
           for mg in (m, 0.05) for h in (0.0, 0.5) for p in RATES[1:] for n in SIZES]
    need = [{"p": p, "shared": h, "margin": mg, "target": t, "n": needed(p, mg, h, t, rng)}
            for mg in (m, 0.05) for h in (0.0, 0.5) for p in RATES[1:] for t in (0.2, 0.1)]
    power = [{"p": p, "drop": d, "n": n, "blocked": block_rate(n, p, p + d, m, 0.0, args.sims, rng)}
             for p in (0.02, 0.10) for d in (0.03, 0.05, 0.10, 0.37) for n in SIZES]
    x = g.max_drop_pp / 100
    acc = [{"err": e, "n": n, "blocked": block_rate(n, e, e, x, 0.5, args.sims, rng)} for e in (0.05, 0.10, 0.20) for n in (150, 450, 1500, 5000)]
    fm = g.false_emission_margin_pp / 100       # phát nhầm: cận trên của (canary - stable) = cận dưới của (stable - canary)
    fe = [{"rate": e, "n": n, "blocked": block_rate(n, e, e, fm, 0.0, args.sims, rng)} for e in (0.0, 0.01, 0.03) for n in (60, 300, 1500, 5000)]
    data = {"date": time.strftime("%Y-%m-%d"), "gate": g.model_dump(), "full": full, "path": path, "sim": sim, "need": need,
            "power": power, "accuracy": acc, "false_emission": fe, "sims": args.sims}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "gate_aa.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    md = report(data)
    (args.out / "gate_aa.md").write_text(md, encoding="utf-8", newline="\n")
    print(md)
    return 0


def grid(rows: list[dict[str, Any]], row: str, cols: tuple[int, ...], head: str, fmt: str = "{:.0%}") -> list[str]:
    keys = list(dict.fromkeys(r[row] for r in rows))
    get = {(r[row], r["n"]): r["blocked"] for r in rows}
    return [f"| {head} | " + " | ".join(f"n = {n}" for n in cols) + " |", "|---" * (len(cols) + 1) + "|",
            *(f"| {fmt.format(k)} | " + " | ".join(f"{get[(k, n)]:.0%}" for n in cols) + " |" for k in keys)]


def report(d: dict[str, Any]) -> str:
    g = d["gate"]
    m = g["first_pass_margin_pp"] / 100
    ok = sum(r["passed"] for r in d["full"])
    md = ["# A/A cho cổng phát hành và cỡ mẫu cần có", "",
          f"Sinh bởi `python -m tools.gate_aa` ({d['date']}). **LLM mock, chưa có số liệu LLM thật.** Seed mới: 8001+ (GĐ6 dùng 0–999, "
          "thí nghiệm C dùng 7001–7003).", "",
          f"Quy tắc: chặn khi cận tin cậy {g['confidence']:.0%} một phía của (canary − stable) vượt biên. Biên: pass schema "
          f"{g['first_pass_margin_pp']:g} điểm, accuracy và macro-F1 X = {g['max_drop_pp']:g} điểm, phát nhầm "
          f"{g['false_emission_margin_pp']:g} trên 100 từ. Cỡ mẫu hiện tại: {g['first_pass_n']} chuỗi gloss mỗi bên, "
          f"{30 * g['stream_passes']} lượt ký.", "",
          "## 1. Cổng đầy đủ, canary giống hệt stable", "",
          f"Đạt {ok}/{len(d['full'])} seed, mock sai lần đầu 5% ở cả hai bên. Phần nhận dạng cho hiệu đúng bằng 0 ở mọi seed vì cùng một "
          "mô hình chấm trên cùng dữ liệu: đây là hệ quả của cách dựng, không phải bằng chứng về tỷ lệ chặn nhầm.", "",
          "## 2. Chặn nhầm ở điều kiện pass schema", "",
          f"Đi đúng đường ghép câu thật, {g['first_pass_n']} chuỗi mỗi bên, {d['path'][0]['reps']} lần lặp. Hai bên có cùng tỷ lệ sai lần đầu, "
          "lỗi độc lập với nhau.", "",
          "| tỷ lệ sai lần đầu của cả hai bên | chặn nhầm |", "|---|---|",
          *(f"| {r['p']:.0%} | {r['blocked']}/{r['reps']} ({r['blocked'] / r['reps']:.0%}) |" for r in d["path"]), "",
          "## 3. Chặn nhầm theo cỡ mẫu", "",
          f"Mô phỏng {d['sims']} lần mỗi ô, cùng hàm tính cận với cổng. n = số chuỗi gloss mỗi bên.", ""]
    for mg in (m, 0.05):
        for h, name in ((0.0, "lỗi hai bên độc lập (xấu nhất)"), (0.5, "một nửa số lỗi do câu khó, hai bên cùng sai")):
            md += [f"**Biên {100 * mg:g} điểm, {name}**", "",
                   *grid([r for r in d["sim"] if r["margin"] == mg and r["shared"] == h], "p", SIZES, "sai lần đầu"), ""]
    md += ["Số chuỗi mỗi bên cần có để chặn nhầm không quá mức mong muốn (bước 50, tìm tới 4000):", "",
           "| sai lần đầu | lỗi | biên 3, chặn nhầm ≤ 20% | biên 3, ≤ 10% | biên 5, ≤ 20% | biên 5, ≤ 10% |", "|---|---|---|---|---|---|"]
    get = {(r["p"], r["shared"], r["margin"], r["target"]): r["n"] for r in d["need"]}
    for p in RATES[1:]:
        for h, name in ((0.0, "độc lập"), (0.5, "nửa chung")):
            md.append(f"| {p:.0%} | {name} | " + " | ".join(str(get[(p, h, mg, t)] or "> 4000") for mg in (m, 0.05) for t in (0.2, 0.1)) + " |")
    md += ["", "## 4. Bắt đúng khi canary kém thật (biên 3 điểm, lỗi độc lập)", "",
           "Hàng \"kém 3 điểm\" là đúng ở biên: 100% trừ đi ô đó là khả năng lọt, theo thiết kế không quá khoảng 5%.", "",
           "| stable sai | canary kém thật | " + " | ".join(f"n = {n}" for n in SIZES) + " |", "|---" * (len(SIZES) + 2) + "|"]
    pw = {(r["p"], r["drop"], r["n"]): r["blocked"] for r in d["power"]}
    for p, dr in dict.fromkeys((r["p"], r["drop"]) for r in d["power"]):
        md.append(f"| {p:.0%} | {100 * dr:g} điểm | " + " | ".join(f"{pw[(p, dr, n)]:.0%}" for n in SIZES) + " |")
    md += ["", "## 5. Hai mô hình nhận dạng khác nhau nhưng tốt như nhau", "",
           f"Accuracy, biên X = {g['max_drop_pp']:g} điểm, một nửa số lỗi chung, các mẫu coi là độc lập (thực tế cụm theo người ký nên còn khó hơn). "
           "n = số mẫu test.", "",
           *grid(d["accuracy"], "err", (150, 450, 1500, 5000), "tỷ lệ sai của cả hai"), "",
           f"Phát nhầm, biên {g['false_emission_margin_pp']:g} trên 100 từ, n = số lượt ký:", "",
           *grid(d["false_emission"], "rate", (60, 300, 1500, 5000), "phát nhầm của cả hai, trên 100 từ"), ""]
    return "\n".join(md)


if __name__ == "__main__":
    raise SystemExit(main())
