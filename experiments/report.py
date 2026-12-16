"""Bảng và biểu đồ kết quả GĐ7.

    python -m experiments.report --a <exp_a.json> --b <exp_b.json> --c <exp_c.json>     # -> docs/gd7/results.md + results_*.png
    python -m experiments.report --template     # -> docs/gd7/templates/: bảng trống + biểu đồ MẪU vẽ từ số giả lập

Kết quả mock bị từ chối, trừ khi có --allow-mock (khi đó ghi vào --out, không ghi vào docs/gd7). Biểu đồ mẫu có chữ "MẪU:
SỐ LIỆU GIẢ LẬP" in đè lên hình.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any

from backend.config import ROOT
from experiments.common import MOCK_WARNING, MockNotAllowed, rate

DOCS = ROOT / "docs" / "gd7"
LABEL_A = {"no_retry": "không retry", "retry1": "retry 1", "retry3": "retry 3", "retry3_err": "retry 3 + báo lỗi"}
LABEL_MODE = {"on": "bật xác thực", "off": "tắt xác thực"}
E = ""                                  # ô trống của bảng mẫu


def pc(r: dict[str, Any] | None, ci: bool = True) -> str:
    if r is None or r.get("rate") is None:
        return E
    s = f"{r['rate']:.1%}"
    return s + (f" ({r['ci95'][0]:.1%}–{r['ci95'][1]:.1%})" if ci else "")


def nu(v: float | None, d: int = 0) -> str:
    return E if v is None else f"{v:.{d}f}"


def tbl(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(r) + " |" for r in rows)]


# ---- bảng -------------------------------------------------------------------------------------------------------
def markdown_a(p: dict[str, Any]) -> str:
    md = [] if p.get("complete", True) else [f"> **CHƯA ĐỦ**: {p['stopped']}", ""]
    md += _spending(p)
    md += ["### A1. Tỷ lệ câu theo cách retry và mức xác thực", "",
           "Ngoặc là khoảng tin cậy 95% (Wilson). \"Hợp lệ (chấm chặt)\" = câu do LLM viết và đạt format+semantic, chấm "
           "cùng một thước cho mọi ô.", ""]
    md += tbl(["mức xác thực", "retry", "n", "hợp lệ (chấm chặt)", "câu sai lọt qua", "đạt lần đầu", "fallback"],
              [[c["level"], LABEL_A[c["condition"]], nu(c["n"]), pc(c["valid_strict"]), pc(c["leaked"]), pc(c["first_pass"]),
                pc(c["fallback"])] for c in p["cells"]])
    md += ["", "### A2. Cái giá: số lần gọi, token, chi phí, độ trễ", ""]
    md += tbl(["mức xác thực", "retry", "lần gọi TB/câu", "token vào / ra", "chi phí $", "p50 ms", "p95 ms",
               "lỗi format / semantic / gọi"],
              [[c["level"], LABEL_A[c["condition"]], nu(c["mean_attempts"], 2),
                E if c["tokens_in"] is None else f"{c['tokens_in']} / {c['tokens_out']}", nu(c["cost_usd"], 4),
                nu(c["latency_p50_ms"]), nu(c["latency_p95_ms"]),
                E if c["errors"] is None else " / ".join(str(c["errors"][k]) for k in ("format", "semantic", "call"))]
               for c in p["cells"]])
    md += ["", "### A3. So từng cặp trên cùng câu (McNemar chính xác, chỉ số hợp lệ chấm chặt)", ""]
    md += tbl(["mức xác thực", "so sánh", "n", "chỉ cách đầu đúng", "chỉ cách sau đúng", "p", "p (Holm, 6 phép so)"],
              [[r["level"], f"{LABEL_A[r['a']]} → {LABEL_A[r['b']]}", nu(r["n"]), nu(r["only_a"]), nu(r["only_b"]),
                nu(r["p_mcnemar"], 4), nu(r["p_holm"], 4)] for r in p["pairs"]])
    return "\n".join(md)


LABEL_METRIC = {"wrong": "câu sai", "dirty": "lỗi lọt tới người dùng", "compose_error": "lỗi ở bước ghép câu", "fallback": "fallback",
                "crash": "ghép câu ném lỗi (mất câu)"}


def _spending(p: dict[str, Any]) -> list[str]:
    s = p.get("spending")
    if not s:
        return []
    return [f"Chi phí thật: {s['calls']} lần gọi ({s['failed']} lỗi mạng/HTTP đã gọi lại), {s['tokens_in']} token vào, {s['tokens_out']} "
            f"token ra (suy luận {s['reasoning']}), {s['usd']:.3f} USD.", ""]


def _b_part(k: str, d: dict[str, Any], unit: str) -> list[str]:
    md = [f"### {k}1. Theo tỷ lệ bơm lỗi", "", "Hàng 0% là điều kiện thường. Ngoặc là khoảng tin cậy 95% (Wilson).", ""]
    md += tbl([f"tỷ lệ {unit} lỗi", "xác thực", "số câu", "câu có lỗi bơm", "câu sai", "lỗi lọt tới người dùng", "lỗi ở bước ghép câu",
               "fallback", "ghép câu ném lỗi", "gloss đúng còn giữ", "lần gọi TB", "p95 ms"],
              [[f"{c['rate']:.0%}", LABEL_MODE[c["mode"]], nu(c["n"]), nu(c["with_fault"]), pc(c["wrong"]), pc(c["dirty"]),
                pc(c["compose_error"], False), pc(c["fallback"], False), pc(c["crash"], False), pc(c["gloss_kept"], False),
                nu(c["mean_attempts"], 2), nu(c["latency_p95_ms"])] for c in d["cells"]])
    md += ["", f"### {k}2. Bật so với tắt trên cùng câu (McNemar chính xác)", ""]
    md += tbl([f"tỷ lệ {unit} lỗi", "chỉ số", "số câu", "chỉ bật bị", "chỉ tắt bị", "p"],
              [[f"{r['rate']:.0%}", LABEL_METRIC[r["metric"]], nu(r["n"]), nu(r["only_on"]), nu(r["only_off"]), nu(r["p_mcnemar"], 4)]
               for r in d["pairs"] if r["rate"] > 0])
    md += ["", f"### {k}3. Theo loại lỗi (câu chỉ có một loại lỗi, tỷ lệ bơm cao nhất)", ""]
    md += tbl(["loại lỗi", "xác thực", "số câu", *LABEL_METRIC.values()],
              [[f"`{c['fault']}`", LABEL_MODE[c["mode"]], nu(c["n"]), *(nu(c[m]) for m in LABEL_METRIC)] for c in d["by_fault"]])
    return [*md, ""]


def markdown_b(p: dict[str, Any]) -> str:
    md = [] if p.get("complete", True) else [f"> **CHƯA ĐỦ**: {p['stopped']}", ""]
    md += _spending(p)
    md += ["\"Câu sai\" = câu cuối khác chuỗi đã ký ở bất kỳ điểm nào, kể cả thiếu gloss hoặc không có câu. \"Lỗi lọt tới người dùng\" = "
           "mất câu vì ném lỗi, có gloss không hề được ký, hoặc độ tin cậy ngoài [0, 1].", ""]
    if p.get("gloss"):
        md += ["## B-G. Lỗi ở đầu ra nhận dạng (gloss)", "", *_b_part("G", p["gloss"], "gloss")]
    if p.get("keypoint"):
        k = p["keypoint"]
        md += ["## B-K. Lỗi ở keypoint", "",
               f"Gói `{k['bundle']}`, {nu(k['signs'])} lượt ký ({nu(k['sentences'])} câu) từ {nu(k['clips'])} video QIPEDC mà gói đã học: "
               "chỉ so bật với tắt.", "", *_b_part("K", k, "frame"), "### K4. Nhận dạng và frame", ""]
        md += tbl(["tỷ lệ frame lỗi", "xác thực", "frame lỗi", "bị cổng loại", "frame ném lỗi", "gloss nhận đúng", "phát nhầm / 100 từ"],
                  [[f"{c['rate']:.0%}", LABEL_MODE[c["mode"]], nu(c["faulty_frames"]), nu(c["caught_frames"]), nu(c["frame_crashes"]),
                    pc(c["recall"]), nu(c["false_per_100"], 1)] for c in k["recognition"]])
    return "\n".join(md)


def markdown_c(p: dict[str, Any]) -> str:
    md = [] if p.get("complete", True) else [f"> **CHƯA ĐỦ**: {p['stopped']}", ""]
    md += _spending(p)
    md += [f"Seed mới {p['seed_base']}+vòng (GĐ6 hiệu chỉnh trên seed 0–999). Canary {p['mode']['canary_percent']:g}% số phiên.", ""]
    if p["gate"]:
        md += ["### C1. Cổng phát hành", "", "Ô = canary / stable, ngoặc là cận 95% một phía của hiệu (đơn vị %). Máy chủ đặt router 100% vào canary để thấy cổng có chặn thật.", ""]

        def cell(r: dict[str, Any], rule: str) -> str:
            return "<br>".join(E if c["canary"] is None else
                               f"{100 * c['canary']:.1f} / {100 * c['stable']:.1f} ({100 * c['bound']:+.1f}){'' if c['passed'] else ' ✗'}"
                               for c in r["checks"] if c["rule"] == rule)

        md += tbl(["canary", "accuracy", "macro-F1", "phát nhầm / 100 từ", "pass schema lần đầu", "cổng", "phiên canary / tổng"],
                  [[r["title"], *(cell(r, k) for k in ("accuracy", "macro_f1", "false_emission", "first_pass")),
                    E if r["passed"] is None else "đạt" if r["passed"] else "**CHẶN**",
                    E if r["server"] is None else f"{r['server']['canary_sessions']} / {r['server']['sessions']}"] for r in p["gate"]])
        md.append("")
    md += ["### C2. Rollback khi bỏ qua cổng", "", "Chỉ số chính: số câu và thời gian từ lúc bật canary tới lúc phát hiện. Trung vị "
           "(nhỏ nhất–lớn nhất) của các vòng có rollback.", ""]

    def spread(xs: list[float]) -> str:
        return f"{statistics.median(xs):.0f} ({min(xs):.0f}–{max(xs):.0f})" if xs else "–"

    rows = []
    for key in dict.fromkeys(r["scenario"] for r in p["runs"]):
        rs = [r for r in p["runs"] if r["scenario"] == key]
        hit = [r for r in rs if r["rolled_back"]]
        empty = rs[0]["rolled_back"] is None
        rows.append([rs[0]["title"], "rollback" if rs[0]["expect_rollback"] else "không",
                     E if empty else f"{sum(r['rolled_back'] for r in rs)}/{len(rs)}",
                     *([E] * 4 if empty else [spread([r["sentences_seen"]["canary"]["llm"] for r in hit]),
                                              spread([sum(s["llm"] for s in r["sentences_seen"].values()) for r in hit]),
                                              spread([r["seconds_to_rollback"] for r in hit]),
                                              ", ".join(str(r["canary_sessions_affected"]) for r in rs)]),
                     E if empty else ", ".join(sorted({v for r in rs for v in r["violated"]})) or "–",
                     E if empty else str(sum(r["new_canary_sessions_after_rollback"] for r in rs if r["rolled_back"]))])
    md += tbl(["kịch bản", "mong đợi", "rollback", "câu gọi LLM của canary", "câu gọi LLM cả hai bên", "thời gian (s)",
               f"phiên bị ảnh hưởng ở {p['mode']['canary_percent']:g}% (từng vòng)", "ngưỡng vi phạm", "phiên mới vào canary sau rollback"], rows)
    md += ["", "**Quy đổi sang canary 10% (ƯỚC TÍNH, không phải số đo).** Mô phỏng: rollback cần cùng số câu (hoặc frame) ở phía canary, "
           "câu đến đều theo số phiên, mỗi phiên vào canary với xác suất 10%. Ngoặc là khoảng 5–95% của mô phỏng. Cách tính: `experiments.exp_c_canary.at_percent`.", ""]
    rows = []
    for key in dict.fromkeys(r["scenario"] for r in p["runs"]):
        rs = [r for r in p["runs"] if r["scenario"] == key and (r["rolled_back"] or r["rolled_back"] is None)]
        if rs:
            est = [r.get("at_10_percent_est") for r in rs if r.get("at_10_percent_est")]
            rows.append([rs[0]["title"], *(("; ".join(f"{e[k]} ({e[k + '_lo']}–{e[k + '_hi']})" for e in est) if est else E)
                                               for k in ("sessions", "seconds"))])
    md += tbl(["kịch bản", "phiên bị ảnh hưởng, ước tính ở 10% (từng vòng)", "thời gian, ước tính ở 10%, s (từng vòng)"], rows)
    md += ["", "### C3. Pass schema lần đầu đo được (thay cho giả định 40% lần đầu sai của GĐ6 ở kịch bản b)", ""]
    rows = []
    for r in p["runs"]:
        m = r["metrics_at_rollback"] or r["metrics_end"]
        rows.append([r["title"], str(r["round"]),
                     *(pc(rate(round(m[s]["first_pass_rate"] * m[s]["first_pass_n"]), m[s]["first_pass_n"])) if m and
                       m[s]["first_pass_rate"] is not None else E for s in ("stable", "canary")),
                     *((nu(m[s]["first_pass_n"]) if m else E) for s in ("stable", "canary"))])
    md += tbl(["kịch bản", "vòng", "stable", "canary", "câu stable", "câu canary"], rows)
    return "\n".join(md)


# ---- biểu đồ ------------------------------------------------------------------------------------------------------
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
SERIES = ("#257de0", "#f47230")             # slot 1, 2 của bảng màu tham chiếu (kiểm bằng validate_palette.js)


def _axes(n: int, title: str, width: float = 9.0, height: float = 3.6) -> tuple[Any, list[Any]]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, axs = plt.subplots(1, n, figsize=(width, height), facecolor=SURFACE, squeeze=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    for ax in axs[0]:
        ax.set_facecolor(SURFACE)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
    return fig, list(axs[0])


def _save(fig: Any, path: Path, sample: bool) -> Path:
    import matplotlib.pyplot as plt

    fig.tight_layout(rect=(0, 0, 1, 0.95 if not sample else 0.94))
    if sample:
        fig.text(0.5, 0.5, "MẪU: SỐ LIỆU GIẢ LẬP", ha="center", va="center", fontsize=30, color="#b0b0b0", alpha=0.45,
                 rotation=14, fontweight="bold", zorder=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def _bars(ax: Any, groups: list[str], series: list[tuple[str, list[dict[str, Any]]]], title: str) -> None:
    """Cột ngang theo nhóm: tỷ lệ + khoảng tin cậy 95%, ghi số cạnh cột."""
    h = 0.34
    for s, (name, vals) in enumerate(series):
        ys = [i + (s - (len(series) - 1) / 2) * (h + 0.05) for i in range(len(groups))]
        rates = [v["rate"] or 0 for v in vals]
        ax.barh(ys, rates, height=h, color=SERIES[s], label=name, zorder=2)
        for y, v, r in zip(ys, vals, rates):
            lo, hi = v["ci95"] or (r, r)
            ax.plot([lo, hi], [y, y], color=INK, lw=1.1, zorder=3, solid_capstyle="butt")
            ax.text(min(max(hi, r) + 0.02, 1.04), y, f"{r:.0%}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(groups)), groups)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.14)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_title(title, loc="left", fontsize=9.5, color=INK2)


def _lines(ax: Any, xs: list[float], series: list[tuple[str, list[float], list[tuple[float, float]] | None]], title: str,
           percent: bool) -> None:
    for s, (name, ys, cis) in enumerate(series):
        if cis:
            ax.fill_between(xs, [c[0] for c in cis], [c[1] for c in cis], color=SERIES[s], alpha=0.14, lw=0)
        ax.plot(xs, ys, color=SERIES[s], lw=2, marker="os"[s], ms=6, mec=SURFACE, mew=1.2, label=name, zorder=3)
    ax.set_xticks(xs, [f"{x:.0%}" for x in xs])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_title(title, loc="left", fontsize=9.5, color=INK2)
    ax.set_ylim(bottom=0)
    if percent:
        ax.set_ylim(0, 1.03)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])


def _legend(fig: Any, ax: Any) -> None:
    fig.legend(*ax.get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.995, 1.0))


def chart_a(p: dict[str, Any], path: Path, sample: bool = False) -> Path:
    cell = {(c["level"], c["condition"]): c for c in p["cells"]}
    fig, axs = _axes(2, "A. Retry và mức xác thực", height=3.9)
    groups = [c for c in LABEL_A if any(k[1] == c for k in cell)]
    for ax, key, title in ((axs[0], "valid_strict", "Câu hợp lệ (chấm chặt), cao hơn là tốt"),
                           (axs[1], "leaked", "Câu sai lọt qua xác thực, thấp hơn là tốt")):
        _bars(ax, [LABEL_A[g] for g in groups],
              [(f"VALIDATION_LEVEL={lv}", [cell[(lv, g)][key] for g in groups]) for lv in ("format", "format+semantic")], title)
    axs[1].set_yticklabels([])
    _legend(fig, axs[0])
    return _save(fig, path, sample)


def chart_b(p: dict[str, Any], path: Path, sample: bool = False) -> Path:
    panels: list[tuple[list[dict[str, Any]], str, str, str]] = []
    for part, name, unit in (("gloss", "lỗi gloss", "tỷ lệ gloss lỗi"), ("keypoint", "lỗi keypoint", "tỷ lệ frame lỗi")):
        if p.get(part):
            panels += [(p[part]["cells"], "wrong", f"Câu sai ({name})", unit),
                       (p[part]["cells"], "dirty", f"Lọt tới người dùng ({name})", unit)]
    fig, axs = _axes(len(panels), "B. Xác thực đầu ra công cụ: bật và tắt (thấp hơn là tốt)", width=2.9 * len(panels) + 0.4)
    for ax, (cells, key, title, unit) in zip(axs, panels):
        xs = sorted({c["rate"] for c in cells})
        get = {(c["rate"], c["mode"]): c[key] for c in cells}
        _lines(ax, xs, [(LABEL_MODE[m], [get[(x, m)]["rate"] for x in xs], [tuple(get[(x, m)]["ci95"]) for x in xs])
                        for m in ("on", "off")], title, percent=True)
        ax.set_xlabel(unit)
    _legend(fig, axs[0])
    return _save(fig, path, sample)


def chart_c(p: dict[str, Any], path: Path, sample: bool = False) -> Path:
    """Mỗi chấm một vòng: thời gian tới rollback. Vòng không rollback: chấm rỗng ở lúc kết thúc."""
    fig, (ax,) = _axes(1, "C. Thời gian từ lúc bật canary tới rollback (bỏ qua cổng phát hành)")
    keys = list(dict.fromkeys(r["scenario"] for r in p["runs"]))
    titles = {r["scenario"]: r["title"] for r in p["runs"]}
    for i, k in enumerate(keys):
        rs = [r for r in p["runs"] if r["scenario"] == k]
        for j, r in enumerate(rs):
            y = i + (j - (len(rs) - 1) / 2) * 0.17
            done = r["rolled_back"]
            ax.plot(r["seconds_to_rollback"] if done else r["duration_s"], y, "o", ms=8, color=SERIES[0] if done else SURFACE,
                    mec=SERIES[0], mew=1.6, zorder=3)
        n = sum(r["rolled_back"] for r in rs)
        ax.text(1.01, i, f"{n}/{len(rs)} rollback", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=INK)
    import textwrap

    ax.set_yticks(range(len(keys)), [textwrap.fill(titles[k], 44) for k in keys])
    ax.set_ylim(len(keys) - 0.5, -0.5)
    ax.set_xlim(left=0)
    ax.set_xlabel("giây")
    ax.grid(axis="x", color=GRID, lw=0.8)
    h = [ax.plot([], [], "o", ms=8, color=c, mec=SERIES[0], mew=1.6, label=lb)[0]
         for c, lb in ((SERIES[0], "đã rollback"), (SURFACE, "không rollback (hết giờ)"))]
    fig.legend(handles=h, loc="upper right", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.995, 1.0))
    return _save(fig, path, sample)


# ---- mẫu: bảng trống + biểu đồ từ số giả lập --------------------------------------------------------------------------
def sample_payloads(blank: bool, seed: int = 1) -> dict[str, dict[str, Any]]:
    """blank=True: mọi ô số là None (bảng trống). False: số BỊA có seed, chỉ để xem bố cục biểu đồ."""
    from experiments.exp_a_retry import CONDITIONS, LEVELS, PAIRS
    from experiments.exp_b_tool_validation import GLOSS_FAULTS, KP_FAULTS, METRICS, MODES, RATES
    from experiments.exp_c_canary import REAL_TITLES
    from tools import canary_drills as cd

    scenarios = [cd.replace(s, title=REAL_TITLES.get(s.key, s.title)) for s in cd.SCENARIOS]
    rng = random.Random(seed)

    def r(p: float, n: int = 108) -> dict[str, Any] | None:
        return None if blank else rate(min(n, max(0, round(n * p))), n)

    def v(x: float) -> float | None:
        return None if blank else x

    a = {"cells": [], "pairs": [{"level": lv, "a": x, "b": y, "n": None, "only_a": None, "only_b": None, "p_mcnemar": None, "p_holm": None}
                                for lv in LEVELS for x, y in PAIRS]}
    for lv in LEVELS:
        for i, c in enumerate(CONDITIONS):
            q = rng.uniform(0.5, 0.95)
            a["cells"].append({"level": lv, "condition": c, "n": v(108), "valid_strict": r(q), "leaked": r(
                0 if lv != "format" else rng.uniform(0.05, 0.3)), "first_pass": r(q), "fallback": r(1 - q),
                "mean_attempts": v(1 + i / 2), "tokens_in": v(0), "tokens_out": v(0), "cost_usd": v(0.0),
                "latency_p50_ms": v(0), "latency_p95_ms": v(0), "errors": None})
    def part(faults: tuple[str, ...], n: int) -> dict[str, Any]:
        cells = []
        for p in RATES:
            for m in MODES:
                bad = min(1.0, p * rng.uniform(1, 3)) + 0.02
                cells.append({"rate": p, "mode": m, "n": v(n), "with_fault": v(0), "wrong": r(bad, n),
                              "dirty": r(bad / (6 if m == "on" else 1.5), n), "compose_error": r(bad / 2, n), "fallback": r(bad / 3, n),
                              "crash": r(0, n), "gloss_kept": r(1 - p, 4 * n), "mean_attempts": v(1), "latency_p95_ms": v(0)})
        return {"cells": cells, "pairs": [{"rate": p, "metric": m, "n": None, "only_on": None, "only_off": None, "p_mcnemar": None}
                                          for p in RATES for m in METRICS],
                "by_fault": [{"fault": f, "mode": m, "n": None, **dict.fromkeys(METRICS)} for f in faults for m in MODES]}

    b = {"gloss": part(GLOSS_FAULTS, 240),
         "keypoint": {"bundle": "…", "signs": None, "clips": None, "sentences": None, **part(KP_FAULTS, 86), "recognition": [
             {"rate": p, "mode": m, "faulty_frames": None, "caught_frames": None, "frame_crashes": None, "recall": None,
              "false_per_100": None} for p in RATES for m in MODES]}}
    runs = []
    for sc in scenarios:
        for rnd in (1, 2, 3):
            hit = sc.expect_rollback and rng.random() < 0.9
            runs.append({"scenario": sc.key, "title": sc.title, "round": rnd, "expect_rollback": sc.expect_rollback,
                         "rolled_back": None if blank else hit, "seconds_to_rollback": rng.uniform(80, 500) if hit and not blank else None,
                         "duration_s": 900.0, "canary_sessions_affected": 0, "violated": [], "new_canary_sessions_after_rollback": 0,
                         "metrics_at_rollback": None, "metrics_end": None})
    checks = [{"rule": x, "canary": None, "stable": None, "bound": None, "passed": None} for x in ("accuracy", "macro_f1", "false_emission", "first_pass")]
    c = {"seed_base": 7000, "mode": {"canary_percent": 50}, "runs": runs,
         "gate": [{"title": s.title, "checks": checks, "passed": None, "server": None} for s in scenarios]}
    return {"a": a, "b": b, "c": c}


CHARTS = {"a": chart_a, "b": chart_b, "c": chart_c}
TABLES = {"a": markdown_a, "b": markdown_b, "c": markdown_c}
TITLES = {"a": "## A. Retry và mức xác thực", "b": "## B. Xác thực đầu ra công cụ", "c": "## C. Cổng phát hành, canary và rollback"}


def write_template(out: Path) -> list[Path]:
    blank, fake = sample_payloads(True), sample_payloads(False)
    md = ["# Mẫu bảng và biểu đồ kết quả GĐ7", "",
          "Sinh bởi `python -m experiments.report --template`. **Chưa có kết quả nào.** Ô trống sẽ được điền bởi "
          "`python -m experiments.report --a … --b … --c …`. Ba hình dưới đây vẽ từ **số giả lập ngẫu nhiên**, chỉ để "
          "xem bố cục.", ""]
    files = []
    for k in ("a", "b", "c"):
        files.append(CHARTS[k](fake[k], out / f"mau_{k}.png", sample=True))
        md += [TITLES[k], "", f"![MẪU, số liệu giả lập](mau_{k}.png)", "", TABLES[k](blank[k]), ""]
    (out / "README.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    return [out / "README.md", *files]


def write_report(paths: dict[str, Path], out: Path, allow_mock: bool) -> Path:
    data = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in paths.items()}
    if any(d["meta"].get("pilot") for d in data.values()):
        raise SystemExit("Từ chối: kết quả chạy thử (--pilot) không được dùng làm kết quả.")
    mock = [k for k, d in data.items() if d["meta"]["llm_backend"] != "real"]
    if mock and not allow_mock:
        raise MockNotAllowed(f"Từ chối: kết quả {', '.join(mock)} chạy bằng mock. Thêm --allow-mock nếu chỉ thử báo cáo.")
    if mock and out.resolve() == DOCS.resolve():
        raise SystemExit("Kết quả mock không được ghi vào docs/gd7: đặt --out khác.")
    tag = "results_MOCK" if mock else "results"
    md = ["# Kết quả GĐ7", ""] + ([f"> **{MOCK_WARNING}**", ""] if mock else [])
    for k, d in data.items():
        m = d["meta"]
        png = CHARTS[k](d, out / f"{tag}_{k}.png", sample=bool(mock))
        md += [TITLES[k], "", f"LLM `{m['llm_backend']}` · model `{m['model']}` · prompt `{m['prompt_version']}` · nhiệt độ "
               f"{m['temperature']:g} · chạy lúc {m['started_at']} · file `{paths[k].name}`", "", f"![{TITLES[k][3:]}]({png.name})", "",
               TABLES[k](d), ""]
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{tag}.md"
    dest.write_text("\n".join(md), encoding="utf-8", newline="\n")
    return dest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("a", "b", "c"):
        ap.add_argument(f"--{k}", type=Path)
    ap.add_argument("--template", action="store_true")
    ap.add_argument("--allow-mock", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8")
    if args.template:
        print("\n".join(str(p) for p in write_template(args.out or DOCS / "templates")))
        return 0
    paths = {k: getattr(args, k) for k in ("a", "b", "c") if getattr(args, k)}
    if not paths:
        ap.error("cần ít nhất một trong --a, --b, --c, hoặc --template")
    print(write_report(paths, args.out or DOCS, args.allow_mock))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
