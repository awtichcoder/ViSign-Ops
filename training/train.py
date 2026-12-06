"""Huấn luyện và so sánh LSTM và Transformer, lưu gói mô hình, ghi báo cáo đánh giá.

    python -m training.train                          # cả hai kiến trúc
    python -m training.train --arch lstm --epochs 40
    python -m training.train --val-signer S03         # chỉ định người ký giữ lại để kiểm định

Cách chia dữ liệu được chọn tự động theo dữ liệu hiện có:
- "signer"     (≥2 người ký tự quay): train = các người ký còn lại, val = người ký giữ lại,
               test_unseen = video QIPEDC (người lạ). Đây là đánh giá có ý nghĩa.
- "one_signer" (1 người ký): train = người đó, val = QIPEDC (người lạ).
- "bootstrap"  (chưa có mẫu tự quay): train và val đều từ 30 video QIPEDC, val dùng phép tăng cường
               với seed khác. CHỈ là kiểm thử kỹ thuật (smoke test), không đo được khả năng tổng quát
               sang người ký khác.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from backend.recognition.bundle import BLANK, MODELS_DIR, BundleConfig, load_bundle, save_bundle, write_json
from backend.recognition.features import FEATURE_DIM
from backend.recognition.models import build_model, count_params
from backend.vocab import load_vocab
from training.data import AugmentConfig, Clip, build_set, load_clips
from training.evaluate import evaluate, plot_confusion, summary_rows

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "docs" / "gd2"
ARCH_KWARGS: dict[str, dict[str, Any]] = {"lstm": {"d": 128, "layers": 2}, "transformer": {"d": 128, "layers": 3, "heads": 4}}


def choose_split(clips: list[Clip], val_signers: list[str] | None) -> tuple[str, list[Clip], list[Clip], list[Clip]]:
    self_clips = [c for c in clips if c.source == "self"]
    qipedc = [c for c in clips if c.source == "qipedc"]
    signers = sorted({c.signer for c in self_clips})
    if len(signers) >= 2:
        held = val_signers or [signers[-1]]
        train = [c for c in self_clips if c.signer not in held]
        val = [c for c in self_clips if c.signer in held]
        return "signer", train, val, qipedc
    if len(signers) == 1:
        return "one_signer", self_clips, qipedc, []
    return "bootstrap", qipedc, qipedc, []


def predict(model: nn.Module, x: np.ndarray, batch: int = 256) -> np.ndarray:
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(x), batch):
            out.append(model(torch.from_numpy(x[i: i + batch])).argmax(dim=-1).numpy())
    return np.concatenate(out)


def train_one(arch: str, train_clips: list[Clip], val: tuple[np.ndarray, np.ndarray], n_classes: int,
              blank: int, epochs: int, n_per_class: int, seed: int) -> tuple[nn.Module, list[dict[str, float]]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(arch, FEATURE_DIM, n_classes, **ARCH_KWARGS[arch])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    steps_per_epoch = int(np.ceil(n_per_class * (n_classes - 1) / 0.88 / 64))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * steps_per_epoch + 10)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    best_f1, best_state, history = -1.0, None, []
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        x, y = build_set(train_clips, n_per_class, blank, rng)
        order = rng.permutation(len(x))
        model.train()
        losses = []
        for i in range(0, len(order), 64):
            idx = order[i: i + 64]
            logits = model(torch.from_numpy(x[idx]))
            loss = loss_fn(logits, torch.from_numpy(y[idx]))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched.last_epoch < sched.total_steps - 1:
                sched.step()
            losses.append(float(loss.detach()))
        rep = evaluate(val[1], predict(model, val[0]), blank)
        f1 = rep["chung"]["macro_f1"] or 0.0
        history.append({"epoch": ep, "loss": float(np.mean(losses)), "val_acc": rep["chung"]["accuracy"],
                        "val_f1": f1, "blank_recall": rep["blank_recall"], "sec": time.perf_counter() - t0})
        print(f"  [{arch}] epoch {ep:2d} loss {np.mean(losses):.3f}  val acc {rep['chung']['accuracy']:.1%} "
              f"F1 {f1:.1%}  blank {rep['blank_recall']:.0%}  ({history[-1]['sec']:.1f}s)")
        if f1 >= best_f1:   # hòa (val bão hòa) -> giữ epoch muộn hơn, đã hội tụ hơn
            best_f1, best_state = f1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)  # type: ignore[arg-type]
    return model, history


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", action="append", choices=sorted(ARCH_KWARGS), help="mặc định: cả hai")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n-per-class", type=int, default=48, help="số cửa sổ dương mỗi gloss mỗi epoch")
    ap.add_argument("--val-signer", action="append")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=MODELS_DIR)
    args = ap.parse_args(argv)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    vocab = load_vocab()
    labels = vocab.labels + [BLANK]
    blank = len(labels) - 1
    clips = load_clips()
    mode, train_clips, val_clips, unseen = choose_split(clips, args.val_signer)
    missing = sorted(set(vocab.labels) - {c.gloss for c in train_clips})
    print(f"Chế độ chia dữ liệu: {mode} — train {len(train_clips)} clip, val {len(val_clips)}, "
          f"test người lạ {len(unseen)}" + (f". THIẾU gloss trong train: {missing}" if missing else ""))
    if not train_clips:
        print("Không có dữ liệu. Chạy data_collection trước.")
        return 2

    eval_rng = np.random.default_rng(args.seed + 1000)
    val_aug = AugmentConfig() if mode == "bootstrap" else None   # bootstrap: kiểm định trên tăng cường seed khác
    val_set = build_set(val_clips, 40, blank, eval_rng, aug=val_aug)
    unseen_set = build_set(unseen, 40, blank, np.random.default_rng(args.seed + 2000), aug=None) if unseen else None

    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    results = []
    for arch in args.arch or ["lstm", "transformer"]:
        t0 = time.perf_counter()
        model, history = train_one(arch, train_clips, val_set, len(labels), blank, args.epochs, args.n_per_class, args.seed)
        train_s = time.perf_counter() - t0
        rep_val = evaluate(val_set[1], predict(model, val_set[0]), blank)
        rep_unseen = evaluate(unseen_set[1], predict(model, unseen_set[0]), blank) if unseen_set else None
        version = f"{arch}-voc{vocab.version}-{mode}-{stamp}"
        cfg = BundleConfig(version=version, arch=arch, arch_kwargs=ARCH_KWARGS[arch], labels=labels,
                           vocab_version=vocab.version,
                           training={"mode": mode, "epochs": args.epochs, "n_per_class": args.n_per_class,
                                     "seed": args.seed, "train_clips": len(train_clips), "val_clips": len(val_clips),
                                     # để training.latency --signer từ chối đo trên người ký đã có trong train
                                     "train_signers": sorted({c.signer for c in train_clips if c.source == "self"}),
                                     "train_seconds": round(train_s, 1), "history": history},
                           metrics={"val": {k: v for k, v in rep_val.items() if k != "confusion"},
                                    "unseen": ({k: v for k, v in rep_unseen.items() if k != "confusion"}
                                               if rep_unseen else None)})
        folder = save_bundle(model, cfg, args.out)
        infer_ms = load_bundle(folder).time_inference_ms()
        write_json(REPORT_DIR / f"{version}.json", {"config": cfg.model_dump(), "val": rep_val, "unseen": rep_unseen,
                                                     "params": count_params(model), "infer_ms": infer_ms})
        plot_confusion(rep_val, REPORT_DIR / f"confusion_{arch}.png", f"{version} — val ({mode})")
        results.append((arch, version, count_params(model), infer_ms, train_s, rep_val, rep_unseen))
        print(f"→ {folder}  ({count_params(model):,} tham số, suy luận {infer_ms:.2f} ms/cửa sổ)")

    lines = [f"Chế độ: **{mode}**. Train {len(train_clips)} clip, val {len(val_clips)} clip, "
             f"{args.epochs} epoch × {args.n_per_class} cửa sổ/gloss.", ""]
    lines += ["| kiến trúc | tham số | suy luận (ms/cửa sổ) | train (s) | val acc | val macro-F1 | acc số đếm | acc từ thường | blank đúng |",
              "|---|---|---|---|---|---|---|---|---|"]
    for arch, version, n, ms, ts, rv, _ in results:
        lines.append(f"| {arch} | {n:,} | {ms:.2f} | {ts:.0f} | {rv['chung']['accuracy']:.1%} | {rv['chung']['macro_f1']:.1%} "
                     f"| {rv['số đếm']['accuracy']:.1%} | {rv['từ thường']['accuracy']:.1%} | {rv['blank_recall']:.1%} |")
    for arch, version, *_rest, rv, ru in results:
        lines += ["", f"### {arch} (`{version}`)", "", "Kiểm định:", "", *summary_rows(rv), "",
                  "Cặp cần theo dõi (tỷ lệ cửa sổ của từ trái bị đoán thành từ phải):", ""]
        lines += [f"- {k}: {v['rate']:.1%} (n={v['n']})" for k, v in rv["watch_pairs"].items()]
        if ru:
            lines += ["", "Test người lạ (QIPEDC):", "", *summary_rows(ru)]
            lines += [f"- {k}: {v['rate']:.1%} (n={v['n']})" for k, v in ru["watch_pairs"].items()]
        lines += ["", "Nhầm nhiều nhất: " + ", ".join(f"{c['true']}→{c['pred']} ×{c['count']}" for c in rv["top_confusions"][:8])]
    text = "\n".join(lines)
    (REPORT_DIR / "train_summary.md").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
