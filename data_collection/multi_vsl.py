"""Bộ dữ liệu Multi-VSL (Dinh et al., WACV 2025): cách chia của tác giả, ánh xạ nhãn -> gloss, lọc 31 từ, đối chiếu
vùng miền với video QIPEDC.

Dữ liệu Multi-VSL KHÔNG nằm trong repo và KHÔNG được phân phối lại (kể cả keypoint trích từ video): dùng theo sự cho
phép của nhóm tác giả, chỉ cho đồ án học tập/nghiên cứu phi thương mại (docs/data_sources.md mục 1.2). Ai muốn chạy lại
phải tự xin phép nhóm tác giả.

Thư mục (đều nằm trong data/, đã bị .gitignore chặn):

    data/external/multi_vsl/
        splits/{train,val,test}_1_1000_center_ord1.csv   CSV chia dữ liệu của tác giả (repo GitHub, data/label_1_1000/)
        label_map.json | label_map.csv   ánh xạ nhãn số (0..999) -> gloss, nhận từ tác giả (định dạng: LabelMap)
        videos/center/<tên file>.mp4     video góc center của các nhãn đã lọc
        selection.json, needed_center.txt   kết quả lệnh `select`
        paper/                            PDF/phụ lục bài báo (nếu có)
    data/raw/multi_vsl/<slug>/<tên video>.npy   keypoint (lệnh `extract`)

Lệnh:
    python -m data_collection.multi_vsl fetch-splits    # tải 3 CSV center của tác giả qua GitHub API (không có video)
    python -m data_collection.multi_vsl check-splits    # kiểm tra cách chia theo người ký đúng như tác giả
    python -m data_collection.multi_vsl select          # lọc nhãn trùng 31 từ, in danh sách video center cần tải
    python -m data_collection.multi_vsl extract         # trích keypoint (MediaPipe hiện tại, frame như live: JPEG 90)
    python -m data_collection.multi_vsl compare --md docs/multi_vsl/region_check.md   # DTW với video QIPEDC
"""

from __future__ import annotations

import argparse
import csv
import re
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from datetime import date, datetime
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.vocab import GlossEntry, Vocabulary, load_vocab, match_key
from data_collection.sample_io import DATA_RAW, SampleMeta, iter_samples, load_sample

ROOT = Path(__file__).resolve().parents[1]
MVSL_DIR = ROOT / "data" / "external" / "multi_vsl"
SPLITS_DIR = MVSL_DIR / "splits"
VIDEO_DIR = MVSL_DIR / "videos" / "center"
SELECTION_PATH = MVSL_DIR / "selection.json"
NEEDED_PATH = MVSL_DIR / "needed_center.txt"
REPO_API = "https://api.github.com/repos/Etdihatthoc/Multi-VSL_WACV_2025/contents/data/label_1_1000"

Split = Literal["train", "val", "test"]
View = Literal["center", "left", "right"]
SPLITS: tuple[Split, ...] = ("train", "val", "test")

# Cách chia CỦA TÁC GIẢ theo người ký (data/label_1_1000/*_center_ord1.csv), dùng nguyên để so được với bài báo.
# Không có signer25 trong dữ liệu công bố. Train = 21 người còn lại.
ALL_SIGNERS: tuple[str, ...] = tuple(f"{i:02d}" for i in range(1, 32) if i != 25)
OFFICIAL_SPLIT: dict[Split, tuple[str, ...]] = {
    "val": ("03", "08", "27", "31"),
    "test": ("04", "10", "12", "16", "21"),
}
OFFICIAL_SPLIT["train"] = tuple(s for s in ALL_SIGNERS if s not in OFFICIAL_SPLIT["val"] + OFFICIAL_SPLIT["test"])

# 01_Co-Hien_1-100_1-2-3_0108___center_device02_signer01_center_ord1_61.mp4 (có file chỉ một "_" trước góc quay;
# thiết bị có thể là "02_2")
_NAME = re.compile(
    r"_(?P<view>center|left|right)_device(?P<device>[0-9_]+?)_signer(?P<signer>\d+)_(?P=view)"
    r"_ord(?P<ord>\d+)_(?P<label>\d+)\.mp4$"
)


def official_split(signer: str) -> Split:
    for split in SPLITS:
        if signer in OFFICIAL_SPLIT[split]:
            return split
    raise ValueError(f"signer{signer} không có trong cách chia của tác giả")


def signer_id(signer: str) -> str:
    """Mã người ký Multi-VSL trong SampleMeta: "MV04" (tách biệt với người ký tự quay S01…)."""
    return f"MV{signer}"


class MultiVslVideo(BaseModel):
    """Một video trong CSV của tác giả. Nhãn, người ký và góc quay đọc từ tên file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    label: int = Field(ge=0, le=999)
    signer: str = Field(pattern=r"^\d{2}$")
    view: View
    ord: int = 1

    @classmethod
    def parse(cls, name: str, label: int | None = None) -> "MultiVslVideo":
        m = _NAME.search(name)
        if m is None:
            raise ValueError(f"tên video Multi-VSL không đúng mẫu: {name}")
        from_name = int(m["label"])
        if label is not None and label != from_name:
            raise ValueError(f"{name}: nhãn trong CSV ({label}) khác nhãn trong tên file ({from_name})")
        return cls(name=name, label=from_name, signer=f"{int(m['signer']):02d}", view=m["view"], ord=int(m["ord"]))

    @property
    def split(self) -> Split:
        return official_split(self.signer)


def read_split_csv(path: Path, expected: Split | None = None) -> list[MultiVslVideo]:
    """CSV của tác giả (cột name,label[,video_lb_id]). expected: kiểm tra mọi người ký thuộc đúng tập đó."""
    out: list[MultiVslVideo] = []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            v = MultiVslVideo.parse(row["name"].strip(), int(row["label"]))
            if expected is not None and v.split != expected:
                raise ValueError(f"{path.name}: signer{v.signer} thuộc tập {v.split}, không phải {expected}")
            out.append(v)
    return out


def split_csv_path(split: Split, root: Path = SPLITS_DIR) -> Path:
    return root / f"{split}_1_1000_center_ord1.csv"


def load_center_videos(root: Path = SPLITS_DIR) -> list[MultiVslVideo]:
    videos: list[MultiVslVideo] = []
    for split in SPLITS:
        path = split_csv_path(split, root)
        if not path.exists():
            raise FileNotFoundError(f"thiếu {path} — chạy: python -m data_collection.multi_vsl fetch-splits")
        videos += read_split_csv(path, split)
    bad = [v.name for v in videos if v.view != "center"]
    if bad:
        raise ValueError(f"{len(bad)} video không phải góc center, ví dụ {bad[0]}")
    return videos


# ---------------------------------------------------------------------------
# Ánh xạ nhãn số -> gloss (nhận từ tác giả)
# ---------------------------------------------------------------------------

class LabelMapEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    label: int = Field(ge=0, le=999)
    gloss: str = Field(min_length=1)
    region: str | None = None            # vùng miền nếu tác giả cung cấp
    note: str | None = None

    @field_validator("gloss")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = " ".join(v.split())
        if not v:
            raise ValueError("gloss rỗng")
        return v


class LabelMap(BaseModel):
    """data/external/multi_vsl/label_map.json:

        {"source": "bảng nhãn do nhóm tác giả gửi", "received": "2026-12-11",
         "labels": [{"label": 0, "gloss": "xin chào", "region": null, "note": null}, ...]}

    Hoặc label_map.csv với tiêu đề label,gloss (cột region, note tuỳ chọn), UTF-8."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str = ""
    received: date | None = None
    labels: list[LabelMapEntry]

    @model_validator(mode="after")
    def _unique(self) -> "LabelMap":
        ids = [e.label for e in self.labels]
        dup = sorted(k for k, n in Counter(ids).items() if n > 1)
        if dup:
            raise ValueError(f"nhãn bị trùng trong bảng ánh xạ: {dup[:10]}")
        return self

    def gloss_of(self, label: int) -> str | None:
        return next((e.gloss for e in self.labels if e.label == label), None)


def load_label_map(path: Path | None = None) -> LabelMap:
    if path is None:
        for cand in (MVSL_DIR / "label_map.json", MVSL_DIR / "label_map.csv"):
            if cand.exists():
                path = cand
                break
        else:
            raise FileNotFoundError(f"chưa có bảng ánh xạ nhãn -> gloss ({MVSL_DIR}/label_map.json hoặc .csv)")
    if path.suffix.lower() == ".json":
        return LabelMap.model_validate_json(path.read_text(encoding="utf-8"))
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [{k.strip().lower(): (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(f)]
    entries = [LabelMapEntry(label=int(r["label"]), gloss=r["gloss"], region=r.get("region") or None,
                             note=r.get("note") or None) for r in rows]
    return LabelMap(source=f"CSV {path.name}", labels=entries)


# ---------------------------------------------------------------------------
# Lọc nhãn trùng 31 từ
# ---------------------------------------------------------------------------

MatchKind = Literal["gloss", "qipedc", "accepted", "number"]
_PAREN = re.compile(r"\(([^)]*)\)")


def _variants(text: str) -> set[str]:
    """Các khoá so khớp của một tên: cả tên, tên bỏ phần trong ngoặc, các phương án ngăn bởi / ; , và phần
    "giống: X" trong ngoặc (QIPEDC ghi "má (giống: mẹ)")."""
    out: set[str] = set()
    base = _PAREN.sub(" ", text)
    for part in [text, base, *re.split(r"[/;,]", base)]:
        k = match_key(part)
        if k:
            out.add(k)
    for inner in _PAREN.findall(text):
        if ":" in inner and inner.split(":", 1)[0].strip().lower() == "giống":
            out.add(match_key(inner.split(":", 1)[1]))
    return out


def vocab_keys(entry: GlossEntry) -> dict[str, MatchKind]:
    """Khoá so khớp của một gloss trong từ điển -> loại khớp (gloss mạnh nhất, accepted yếu nhất)."""
    keys: dict[str, MatchKind] = {}

    def add(texts: Iterable[str], kind: MatchKind) -> None:
        for t in texts:
            for k in _variants(t):
                keys.setdefault(k, kind)

    add([entry.gloss], "gloss")
    if entry.qipedc is not None:
        add([entry.qipedc.word], "qipedc")
    if entry.number is not None:
        add([str(entry.number), f"số {entry.number}", f"số {entry.gloss}"], "number")
    add(entry.accepted, "accepted")
    return keys


class Match(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gloss: str
    gloss_id: int
    slug: str
    label: int
    mvsl_gloss: str
    kind: MatchKind
    flags: list[str] = Field(default_factory=list)   # lý do cần người duyệt
    videos: list[str] = Field(default_factory=list)  # tên file video center (mọi tập)
    signers: list[str] = Field(default_factory=list)
    per_split: dict[str, int] = Field(default_factory=dict)

    @property
    def needs_review(self) -> bool:
        return bool(self.flags)


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    created: str
    label_map_source: str
    vocab_version: int
    matches: list[Match]
    missing: list[str]                 # gloss (VSL) không khớp nhãn nào
    skipped_groups: list[str]          # gloss ngoài VSL không tra trong Multi-VSL (ILY)

    @property
    def needed_videos(self) -> list[str]:
        return sorted({v for m in self.matches for v in m.videos})


def select(vocab: Vocabulary, label_map: LabelMap, videos: list[MultiVslVideo]) -> Selection:
    """Ghép từng gloss VSL với các nhãn Multi-VSL có tên trùng (kể cả cách viết khác). Không tự chọn khi nhập nhằng:
    mọi ứng viên đều được liệt kê kèm cờ để người dùng duyệt."""
    by_label: dict[int, list[MultiVslVideo]] = defaultdict(list)
    for v in videos:
        by_label[v.label].append(v)
    rank = {"gloss": 0, "qipedc": 1, "number": 2, "accepted": 3}
    found: list[Match] = []
    for entry in vocab.in_group("vsl"):
        keys = vocab_keys(entry)
        for lm in label_map.labels:
            hits = [keys[k] for k in _variants(lm.gloss) if k in keys]
            if not hits:
                continue
            kind = min(hits, key=lambda k: rank[k])
            vids = by_label.get(lm.label, [])
            found.append(Match(
                gloss=entry.gloss, gloss_id=entry.id, slug=entry.slug, label=lm.label, mvsl_gloss=lm.gloss, kind=kind,
                videos=sorted(v.name for v in vids), signers=sorted({v.signer for v in vids}),
                per_split={s: sum(v.split == s for v in vids) for s in SPLITS},
            ))
    labels_per_gloss = Counter(m.gloss for m in found)
    glosses_per_label = Counter(m.label for m in found)
    for m in found:
        if m.kind == "accepted":
            m.flags.append("khớp qua cách viết khác trong câu — có thể là ký hiệu khác")
        if labels_per_gloss[m.gloss] > 1:
            m.flags.append(f"'{m.gloss}' khớp {labels_per_gloss[m.gloss]} nhãn Multi-VSL")
        if glosses_per_label[m.label] > 1:
            others = sorted({o.gloss for o in found if o.label == m.label and o.gloss != m.gloss})
            m.flags.append(f"nhãn {m.label} cũng khớp: {', '.join(others)}")
        if not m.videos:
            m.flags.append("không có video center trong CSV")
    matched = {m.gloss for m in found}
    return Selection(
        created=datetime.now().isoformat(timespec="seconds"), label_map_source=label_map.source,
        vocab_version=vocab.version, matches=sorted(found, key=lambda m: (m.gloss_id, m.label)),
        missing=[e.gloss for e in vocab.in_group("vsl") if e.gloss not in matched],
        skipped_groups=[e.gloss for e in vocab.glosses if e.group != "vsl"],
    )


def selection_table(sel: Selection, vocab: Vocabulary) -> str:
    lines = ["| id | gloss | nhãn MV | gloss Multi-VSL | khớp qua | video center | người ký | train/val/test | cần duyệt |",
             "|---|---|---|---|---|---|---|---|---|"]
    by_gloss: dict[str, list[Match]] = defaultdict(list)
    for m in sel.matches:
        by_gloss[m.gloss].append(m)
    for e in vocab.glosses:
        if e.group != "vsl":
            lines.append(f"| {e.id} | {e.gloss} | – | – | – | – | – | – | ngoài VSL ({e.group}), không tra |")
            continue
        ms = by_gloss.get(e.gloss)
        if not ms:
            lines.append(f"| {e.id} | {e.gloss} | – | **không có** | – | 0 | 0 | – | |")
            continue
        for m in ms:
            ps = "/".join(str(m.per_split.get(s, 0)) for s in SPLITS)
            lines.append(f"| {e.id} | {e.gloss} | {m.label} | {m.mvsl_gloss} | {m.kind} | {len(m.videos)} | "
                         f"{len(m.signers)} | {ps} | {'⚠ ' + '; '.join(m.flags) if m.flags else ''} |")
    lines.append(f"\nKhớp {len({m.gloss for m in sel.matches})}/30 từ VSL, {len(sel.needed_videos)} video center cần tải. "
                 f"Không có trong Multi-VSL: {', '.join(sel.missing) or '(không)'}.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Trích keypoint (cùng pipeline MediaPipe, frame như live)
# ---------------------------------------------------------------------------

def live_prep(width: int = 1280, quality: int = 90) -> Callable[[np.ndarray], np.ndarray]:
    """Frame -> thu nhỏ về `width` (giữ tỉ lệ, như sender.js) -> JPEG `quality` -> giải mã: giống đường đi live."""
    from backend.live.frames import decode_jpeg, encode_jpeg, resize

    def prep(frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        tw = min(width, w)
        th = int(round(tw * h / w / 2) * 2)
        return decode_jpeg(encode_jpeg(resize(frame, tw, th), quality))

    return prep


def extract_selection(sel: Selection, video_dir: Path = VIDEO_DIR, out: Path = DATA_RAW, width: int = 1280,
                      quality: int = 90, force: bool = False) -> tuple[int, int, list[str]]:
    import mediapipe as mp

    from backend.validation_log import ValidationLogger
    from data_collection.extract_videos import LOG_PATH, extract_video
    from data_collection.sample_io import save_sample

    logger = ValidationLogger(LOG_PATH, stage="keypoint", version="multi_vsl", min_interval_s=1.0)
    prep = live_prep(width, quality)
    done = skipped = 0
    missing: list[str] = []
    for m in sel.matches:
        for name in m.videos:
            path = video_dir / name
            target = out / "multi_vsl" / m.slug / f"{Path(name).stem}.npy"
            if not path.exists():
                missing.append(name)
                continue
            if target.exists() and not force:
                skipped += 1
                continue
            v = MultiVslVideo.parse(name)
            raw, info = extract_video(path, logger, prep)
            meta = SampleMeta(
                source="multi_vsl", gloss=m.gloss, gloss_id=m.gloss_id, slug=m.slug, signer_id=signer_id(v.signer),
                n_frames=len(raw), timestamps_ms=info["timestamps_ms"], fps=float(info["fps"]),
                frame_width=int(info["w"]), frame_height=int(info["h"]), aspect=info["w"] / info["h"],
                valid_frames=info["valid"], hands_detected=info["hands"], origin_file=name,
                mediapipe_version=getattr(mp, "__version__", ""), frame_pipeline=f"file:w{width}_q{quality}",
            )
            save_sample(raw, meta, out, name=Path(name).stem)
            done += 1
    return done, skipped, sorted(set(missing))


# ---------------------------------------------------------------------------
# Đối chiếu vùng miền: DTW giữa mẫu Multi-VSL và video QIPEDC đã chọn
# ---------------------------------------------------------------------------

class RegionRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gloss: str
    n: int
    n_signers: int
    own_median: float                 # DTW tới video QIPEDC của chính từ đó (trung vị qua các mẫu)
    own_p90: float
    nearest: str                      # video QIPEDC gần nhất theo trung vị
    nearest_median: float
    own_nearest_share: float          # tỷ lệ mẫu có video QIPEDC gần nhất là chính từ đó
    spread_median: float | None       # DTW giữa các mẫu Multi-VSL cùng từ, khác người ký (mức dao động tự nhiên)
    flag: str                         # "" | "xem lại" | "lệch rõ"


def region_rows(mv: dict[str, list[tuple[str, np.ndarray]]], refs: dict[str, np.ndarray],
                dist: Callable[[np.ndarray, np.ndarray], float], max_pairs: int = 60,
                accept: float = 1.0, seed: int = 0) -> list[RegionRow]:
    """mv: gloss -> [(người ký, chữ ký chuyển động)], refs: gloss -> chữ ký video QIPEDC.

    "lệch rõ": video QIPEDC gần nhất (theo trung vị) KHÔNG phải chính từ đó, hoặc < 50% mẫu gần chính từ đó nhất —
    nhiều khả năng khác biến thể (hoặc khác nghĩa). "xem lại": trung vị DTW tới chính từ đó > ngưỡng `accept` VÀ lớn
    hơn 1.5 × độ dao động giữa người ký Multi-VSL. Không tự gộp: bảng chỉ để người dùng duyệt."""
    rng = np.random.default_rng(seed)
    rows: list[RegionRow] = []
    names = sorted(refs)
    for gloss, samples in sorted(mv.items()):
        if gloss not in refs or not samples:
            continue
        d = np.array([[dist(sig, refs[r]) for r in names] for _, sig in samples])   # (n mẫu, n từ)
        own = d[:, names.index(gloss)]
        med = np.median(d, axis=0)
        near = int(np.argmin(med))
        share = float(np.mean(np.argmin(d, axis=1) == names.index(gloss)))
        pairs = [(i, j) for i in range(len(samples)) for j in range(i + 1, len(samples))
                 if samples[i][0] != samples[j][0]]
        if len(pairs) > max_pairs:
            pairs = [pairs[k] for k in rng.choice(len(pairs), max_pairs, replace=False)]
        spread = float(np.median([dist(samples[i][1], samples[j][1]) for i, j in pairs])) if pairs else None
        own_med = float(np.median(own))
        if names[near] != gloss or share < 0.5:
            flag = "lệch rõ"
        elif own_med > accept and (spread is None or own_med > 1.5 * spread):
            flag = "xem lại"
        else:
            flag = ""
        rows.append(RegionRow(
            gloss=gloss, n=len(samples), n_signers=len({s for s, _ in samples}), own_median=own_med,
            own_p90=float(np.percentile(own, 90)), nearest=names[near], nearest_median=float(med[near]),
            own_nearest_share=share, spread_median=spread, flag=flag,
        ))
    return rows


def region_table(rows: list[RegionRow]) -> str:
    lines = ["| gloss | mẫu | người ký | DTW tới QIPEDC của từ (trung vị / p90) | QIPEDC gần nhất | % mẫu gần đúng từ | "
             "dao động giữa người ký MV | đánh giá |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        sp = f"{r.spread_median:.2f}" if r.spread_median is not None else "–"
        flag = {"lệch rõ": "⚠ **lệch rõ**", "xem lại": "? xem lại", "": "khớp"}[r.flag]
        lines.append(f"| {r.gloss} | {r.n} | {r.n_signers} | {r.own_median:.2f} / {r.own_p90:.2f} | "
                     f"{r.nearest} {r.nearest_median:.2f} | {r.own_nearest_share:.0%} | {sp} | {flag} |")
    return "\n".join(lines)


def compare(root: Path = DATA_RAW, max_per_gloss: int = 40, seed: int = 0) -> list[RegionRow]:
    from data_collection.compare_signs import dtw_distance, motion_signature

    vocab = load_vocab()
    refs: dict[str, np.ndarray] = {}
    for e in vocab.with_qipedc:
        npy = root / "qipedc" / e.slug / f"{e.qipedc.id}.npy"
        if npy.exists():
            raw, meta = load_sample(npy)
            sig = motion_signature(raw, meta.timestamps_ms, meta.aspect)
            if sig is not None:
                refs[e.gloss] = sig
    rng = np.random.default_rng(seed)
    mv: dict[str, list[tuple[str, np.ndarray]]] = defaultdict(list)
    by_gloss: dict[str, list[Path]] = defaultdict(list)
    for npy in iter_samples(root, "multi_vsl"):
        by_gloss[npy.parent.name].append(npy)
    for slug, files in by_gloss.items():
        if len(files) > max_per_gloss:   # lấy mẫu đều theo người ký thì tốt hơn, nhưng ngẫu nhiên có seed là đủ để duyệt
            files = [files[i] for i in sorted(rng.choice(len(files), max_per_gloss, replace=False))]
        for npy in files:
            raw, meta = load_sample(npy)
            sig = motion_signature(raw, meta.timestamps_ms, meta.aspect)
            if sig is not None:
                mv[meta.gloss].append((meta.signer_id, sig))
    return region_rows(mv, refs, dtw_distance, seed=seed)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def fetch_splits(dest: Path = SPLITS_DIR) -> list[Path]:
    """Tải 3 CSV center (train/val/test) từ repo GitHub của tác giả qua GitHub API. Chỉ là danh sách tên file + nhãn."""
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for split in SPLITS:
        name = split_csv_path(split, dest).name
        req = urllib.request.Request(f"{REPO_API}/{name}", headers={"Accept": "application/vnd.github.raw"})
        with urllib.request.urlopen(req, timeout=60) as r:   # noqa: S310 — URL cố định, https
            data = r.read()
        (dest / name).write_bytes(data)
        out.append(dest / name)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch-splits", help="tải CSV chia dữ liệu (center) của tác giả")
    sub.add_parser("check-splits", help="kiểm tra cách chia theo người ký")
    p_sel = sub.add_parser("select", help="lọc nhãn trùng 31 từ, ghi selection.json + needed_center.txt")
    p_sel.add_argument("--label-map", type=Path)
    p_sel.add_argument("--md", type=Path, help="ghi bảng Markdown")
    p_ext = sub.add_parser("extract", help="trích keypoint các video center đã tải")
    p_ext.add_argument("--width", type=int, default=1280)
    p_ext.add_argument("--jpeg-quality", type=int, default=90)
    p_ext.add_argument("--force", action="store_true")
    p_cmp = sub.add_parser("compare", help="DTW giữa mẫu Multi-VSL và video QIPEDC (đối chiếu vùng miền)")
    p_cmp.add_argument("--max-per-gloss", type=int, default=40)
    p_cmp.add_argument("--md", type=Path)
    args = ap.parse_args(argv)

    if args.cmd == "fetch-splits":
        for p in fetch_splits():
            print(f"  + {p.relative_to(ROOT)} ({p.stat().st_size // 1024} KB)")
        return 0
    if args.cmd == "check-splits":
        videos = load_center_videos()
        for split in SPLITS:
            vs = [v for v in videos if v.split == split]
            print(f"{split:5s}: {len(vs):6d} video, {len({v.label for v in vs})} nhãn, người ký "
                  f"{', '.join(sorted({v.signer for v in vs}))}")
        absent = sorted(set(ALL_SIGNERS) - {v.signer for v in videos})
        print(f"Đúng cách chia của tác giả: train 21 người, val {', '.join(OFFICIAL_SPLIT['val'])}, "
              f"test {', '.join(OFFICIAL_SPLIT['test'])}; không có signer25. "
              f"Người ký trong danh sách nhưng không có video: {', '.join(absent) or 'không'}")
        return 0
    if args.cmd == "select":
        vocab = load_vocab()
        sel = select(vocab, load_label_map(args.label_map), load_center_videos())
        SELECTION_PATH.write_text(sel.model_dump_json(indent=1), encoding="utf-8")
        NEEDED_PATH.write_text("\n".join(sel.needed_videos) + "\n", encoding="utf-8")
        text = selection_table(sel, vocab)
        print(text)
        print(f"Đã ghi {SELECTION_PATH.relative_to(ROOT)} và {NEEDED_PATH.relative_to(ROOT)} "
              f"(tải vào {VIDEO_DIR.relative_to(ROOT)}/)")
        if args.md:
            args.md.parent.mkdir(parents=True, exist_ok=True)
            args.md.write_text("# Multi-VSL: đối chiếu 31 từ\n\n" + text + "\n", encoding="utf-8")
        return 0
    if args.cmd == "extract":
        sel = Selection.model_validate_json(SELECTION_PATH.read_text(encoding="utf-8"))
        done, skipped, missing = extract_selection(sel, width=args.width, quality=args.jpeg_quality, force=args.force)
        print(f"Đã trích {done}, bỏ qua {skipped} (đã có). Thiếu {len(missing)} video trong {VIDEO_DIR}.")
        return 0
    rows = compare(max_per_gloss=args.max_per_gloss)
    text = region_table(rows)
    print(text)
    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text("# Multi-VSL: đối chiếu vùng miền với video QIPEDC\n\n" + text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
