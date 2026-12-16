"""Nạp mẫu, cắt cửa sổ huấn luyện và tăng cường dữ liệu.

Một Clip là một chuỗi RAW đầy đủ (mẫu tự quay 2.67 s, hoặc cả video tham chiếu) kèm đoạn ký.
Từ mỗi Clip sinh ngẫu nhiên:
- cửa sổ DƯƠNG: chứa trọn đoạn ký (cho phép hụt ≤ 10% ở hai đầu), tốc độ ×0.8–1.25, vị trí ngẫu nhiên;
- cửa sổ BLANK: chỉ chạm ≤ 20% đoạn ký (tay đang nghỉ, mới bắt đầu hoặc vừa kết thúc). Lớp này dạy
  mô hình rằng "một cử chỉ ký dở chưa phải là từ", tránh phát gloss sớm và sai trên luồng.
Sau đó tăng cường không gian (xoay, co giãn, dịch, cỡ bàn tay, nhiễu, mất tay vài frame) trên
đặc trưng đã chuẩn hóa theo vai. Không lật trái/phải vì tay thuận mang thông tin.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from backend.keypoints import layout as L
from backend.keypoints.window import WINDOW_FRAMES, WINDOW_MS, signing_segment
from backend.recognition.features import N_POINTS, window_features
from backend.vocab import load_vocab
from data_collection.sample_io import DATA_RAW, Split, iter_samples, load_sample

POSE_PTS = slice(0, 25)
LEFT_PTS = slice(25 + 31, 25 + 31 + 21)
RIGHT_PTS = slice(25 + 31 + 21, N_POINTS)
NUMBER_CATEGORY = "số đếm"


@dataclass(frozen=True)
class Clip:
    raw: np.ndarray            # (T, 1605)
    ts: np.ndarray             # (T,) ms, float
    aspect: float
    label: int                 # id gloss trong vocab
    gloss: str
    source: str                # "self" | "qipedc" | "multi_vsl"
    signer: str
    seg: tuple[float, float]   # đoạn ký [đầu, cuối) theo ms
    name: str

    @property
    def seg_ms(self) -> float:
        return self.seg[1] - self.seg[0]


def load_clips(root: object = DATA_RAW, sources: tuple[str, ...] = ("self", "qipedc"),
               split: Split = "train") -> list[Clip]:
    """Nạp mẫu. split="train" (mặc định, dùng cho huấn luyện/kiểm định): BỎ QUA mọi mẫu split="test", kể cả khi
    nằm nhầm thư mục. split="test": chỉ nạp tập test tự quay ở data/raw/<nguồn>_test/."""
    vocab = load_vocab()
    clips: list[Clip] = []
    for source in sources:
        folder = f"{source}_test" if split == "test" else source
        for npy in iter_samples(root, folder):  # type: ignore[arg-type]
            raw, meta = load_sample(npy)
            if meta.is_test != (split == "test"):
                continue
            if meta.gloss not in vocab:
                continue
            entry = vocab.find(meta.gloss)
            if source == "qipedc" and (entry.qipedc is None or npy.stem != entry.qipedc.id):
                continue
            ts = np.asarray(meta.timestamps_ms, dtype=np.float64)
            seg = signing_segment(raw, ts, meta.aspect)
            if seg is None:
                continue
            seg_ms = (float(ts[seg[0]]), float(ts[seg[1]] + 1000.0 / meta.fps))
            clips.append(Clip(raw, ts, meta.aspect, entry.id, entry.gloss, source, meta.signer_id, seg_ms,
                              f"{source}/{entry.slug}/{npy.stem}"))
    return clips


# ---------------------------------------------------------------------------
# Tăng cường trên đặc trưng (T, 294) đã chuẩn hóa theo vai
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AugmentConfig:
    rot_deg: float = 12.0        # xoay trong mặt phẳng ảnh
    scale: float = 0.12          # co giãn toàn thân ±12%
    shift: float = 0.10          # dịch ±0.1 độ rộng vai
    hand_scale: float = 0.12     # cỡ bàn tay ±12% quanh cổ tay (khác người ký)
    noise: float = 0.01          # nhiễu Gauss (độ rộng vai)
    hand_drop_p: float = 0.3     # xác suất mất tay một đoạn ngắn (MediaPipe bỏ sót)
    hand_drop_max: int = 8       # số frame tối đa bị mất
    # FPS live thấp và không đều (MediaPipe ở backend, hàng đợi bỏ frame cũ): giảm mẫu chuỗi gốc xuống
    # ngẫu nhiên fps_range FPS (bước lệch ±fps_jitter) TRƯỚC khi nội suy về 80 frame
    fps_p: float = 0.5
    fps_range: tuple[float, float] = (8.0, 15.0)
    fps_jitter: float = 0.2
    # nhiễu MediaPipe THẬT (MP_NOISE, đo bằng tools.noise_floor): mp_noise = hệ số (1 = như đo được), áp dụng cho
    # cửa sổ với xác suất mp_noise_p
    mp_noise: float = 1.0
    mp_noise_p: float = 0.5


# Nhiễu của MediaPipe đo được (docs/gd4/noise_floor.md, phép thử JPEG 95 trên 10 video QIPEDC): cùng frame, thay đổi
# không nhìn thấy được, keypoint tay vẫn dao động. Đơn vị = bề rộng vai, độ lệch chuẩn theo x / y / z.
MP_NOISE = {
    "calm_rigid": (0.0054, 0.0150, 0.0089),    # frame thường: lệch cả bàn tay
    "calm_point": (0.0070, 0.0127, 0.0046),    # frame thường: lệch từng điểm quanh tâm bàn tay
    "jump_frac": 0.023,                         # tỷ lệ frame "nhảy" (sai số TB > 0.1 vai)
    "jump_run": 1.2,                            # số frame liền nhau trung bình của một cú nhảy (tối đa 3)
    "jump_rigid": (0.018, 0.112, 0.045),        # khi nhảy: lệch cả bàn tay (RMS), chủ yếu theo y
    "jump_point": (0.0223, 0.0774, 0.0198),     # khi nhảy: lệch từng điểm
    "drop_frac": 0.03,                          # tỷ lệ frame mỗi tay bị thấy/mất lệch (57% sát lúc tay vào/ra khung)
    "drop_run": 1.5,
}


def _runs(n: int, frac: float, mean_run: float, rng: np.random.Generator) -> list[tuple[int, int]]:
    """Các đoạn [đầu, cuối) chiếm khoảng `frac` của n frame, độ dài theo phân phối hình học trung bình mean_run."""
    if frac <= 0:
        return []
    starts = np.flatnonzero(rng.random(n) < min(1.0, frac / max(mean_run, 1.0)))
    return [(int(a), int(min(n, a + rng.geometric(1 / max(mean_run, 1.0))))) for a in starts]


def mediapipe_noise(t: int, rng: np.random.Generator, k: float = 1.0, hold: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Nhiễu kiểu MediaPipe cho hai tay -> (độ lệch (t, 2, 21, 3), mất tay (t, 2) bool).

    k nhân biên độ dao động thường và tần suất nhảy / mất tay. hold: mỗi mẫu nhiễu giữ trong `hold` frame cửa sổ
    (live ~10 FPS nội suy lên 80 frame / 2.67 s thì một frame thật trải ~3 frame cửa sổ)."""
    m = MP_NOISE
    n = -(-t // max(hold, 1))
    off = np.zeros((n, 2, 21, 3), np.float32)
    drop = np.zeros((n, 2), bool)
    for h in range(2):
        rigid = rng.normal(0, m["calm_rigid"], (n, 1, 3)) * k
        point = rng.normal(0, m["calm_point"], (n, 21, 3)) * k
        for a, b in _runs(n, m["jump_frac"] * k, m["jump_run"], rng):
            rigid[a:b] += rng.normal(0, m["jump_rigid"], 3)          # cả bàn tay lệch cùng một hướng suốt cú nhảy
            point[a:b] = rng.normal(0, m["jump_point"], (b - a, 21, 3))
        for a, b in _runs(n, m["drop_frac"] * k, m["drop_run"], rng):
            drop[a:b, h] = True
        off[:, h] = rigid + point
    if hold > 1:
        off, drop = np.repeat(off, hold, axis=0), np.repeat(drop, hold, axis=0)
    return off[:t], drop[:t]


def augment_features(feat: np.ndarray, rng: np.random.Generator, cfg: AugmentConfig = AugmentConfig(),
                     hold: int = 1) -> np.ndarray:
    t = len(feat)
    p = feat.reshape(t, N_POINTS, 3).copy()
    present = np.any(p != 0, axis=2)                       # (T, 98) điểm nào có dữ liệu

    for pts in (LEFT_PTS, RIGHT_PTS):
        wrist = p[:, pts.start: pts.start + 1]
        p[:, pts] = wrist + (p[:, pts] - wrist) * (1 + rng.uniform(-cfg.hand_scale, cfg.hand_scale))

    th = np.deg2rad(rng.uniform(-cfg.rot_deg, cfg.rot_deg))
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], dtype=np.float32)
    s = 1 + rng.uniform(-cfg.scale, cfg.scale)
    p[..., :2] = (p[..., :2] @ rot.T) * s + rng.uniform(-cfg.shift, cfg.shift, 2)
    p[..., 2] *= s
    p += rng.normal(0, cfg.noise, p.shape).astype(np.float32)

    if cfg.mp_noise > 0 and rng.random() < cfg.mp_noise_p:
        off, drop = mediapipe_noise(t, rng, cfg.mp_noise, hold)
        for h, pts in enumerate((LEFT_PTS, RIGHT_PTS)):
            p[:, pts] += off[:, h]
            present[drop[:, h], pts] = False

    if rng.random() < cfg.hand_drop_p:
        pts = LEFT_PTS if rng.random() < 0.5 else RIGHT_PTS
        n = int(rng.integers(1, cfg.hand_drop_max + 1))
        start = int(rng.integers(0, max(1, t - n)))
        present[start: start + n, pts] = False

    p[~present] = 0.0
    return p.reshape(t, -1).astype(np.float32)


# ---------------------------------------------------------------------------
# Cắt cửa sổ
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WindowConfig:
    speed: tuple[float, float] = (0.8, 1.25)   # thời lượng cửa sổ = WINDOW_MS × speed
    max_cut: float = 0.10                      # cửa sổ dương được hụt ≤10% đoạn ký mỗi đầu
    blank_overlap: float = 0.20                # cửa sổ blank chạm ≤20% đoạn ký
    blank_extra_ms: float = 1200.0             # blank lệch thêm tối đa (ra ngoài clip = tư thế nghỉ)


def positive_span(clip: Clip, rng: np.random.Generator, cfg: WindowConfig) -> tuple[float, float]:
    dur = WINDOW_MS * rng.uniform(*cfg.speed)
    a, b = clip.seg
    seg = b - a
    if seg <= dur:
        c = cfg.max_cut * seg
        start = rng.uniform(b - dur - c, a + c)
    else:  # từ dài hơn cửa sổ: lấy phần giữa
        start = rng.uniform(a, b - dur)
    return start, start + dur


def blank_span(clip: Clip, rng: np.random.Generator, cfg: WindowConfig) -> tuple[float, float]:
    dur = WINDOW_MS * rng.uniform(*cfg.speed)
    a, b = clip.seg
    touch = cfg.blank_overlap * (b - a) * rng.random()
    if rng.random() < 0.5:   # trước khi ký: cửa sổ kết thúc ngay sau khi bắt đầu ký
        end = a + touch - rng.uniform(0, cfg.blank_extra_ms)
        return end - dur, end
    start = b - touch + rng.uniform(0, cfg.blank_extra_ms)   # sau khi ký
    return start, start + dur


def subsample_fps(raw: np.ndarray, ts: np.ndarray, fps: float, rng: np.random.Generator,
                  jitter: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Giả lập live ở `fps` FPS: giữ các frame gần nhất sau mỗi mốc lấy mẫu (bước lệch ±jitter, pha ngẫu nhiên).

    Chuỗi gốc đã thưa hơn `fps` thì giữ nguyên.
    """
    t = np.asarray(ts, dtype=np.float64)
    step = 1000.0 / fps
    if len(t) < 3 or np.median(np.diff(t)) >= step:
        return raw, t
    marks, cur = [], t[0] + rng.uniform(0, step)
    while cur <= t[-1]:
        marks.append(cur)
        cur += step * (1 + rng.uniform(-jitter, jitter))
    idx = np.unique(np.clip(np.searchsorted(t, marks), 0, len(t) - 1))
    if len(idx) < 2:
        idx = np.array([0, len(t) - 1])
    return raw[idx], t[idx]


def make_window(clip: Clip, span: tuple[float, float], rng: np.random.Generator | None,
                aug: AugmentConfig | None) -> np.ndarray:
    raw, ts = clip.raw, clip.ts
    hold = 1
    if rng is not None and aug is not None and aug.fps_p > 0 and rng.random() < aug.fps_p:
        fps = rng.uniform(*aug.fps_range)
        raw, ts = subsample_fps(raw, np.asarray(ts), fps, rng, aug.fps_jitter)
        hold = max(1, round(WINDOW_FRAMES * 1000.0 / (span[1] - span[0]) / fps))   # frame cửa sổ / frame thật
    feat = window_features(raw, ts, clip.aspect, span_ms=span)
    return augment_features(feat, rng, aug, hold) if (rng is not None and aug is not None) else feat


def build_set(
    clips: list[Clip], n_per_class: int, blank_index: int, rng: np.random.Generator,
    aug: AugmentConfig | None = AugmentConfig(), win: WindowConfig = WindowConfig(), blank_frac: float = 0.12,
    sources: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Bộ cửa sổ cân bằng lớp: n_per_class cửa sổ dương mỗi gloss + blank_frac cửa sổ blank.
    sources (nếu có): được nối thêm chỉ số mẫu nguồn (trong `clips`) của từng cửa sổ."""
    by_label: dict[int, list[tuple[int, Clip]]] = defaultdict(list)
    for i, c in enumerate(clips):
        by_label[c.label].append((i, c))
    picked: list[int] = [] if sources is None else sources
    xs, ys = [], []
    for label, group in sorted(by_label.items()):
        for _ in range(n_per_class):
            i, c = group[int(rng.integers(len(group)))]
            picked.append(i)
            xs.append(make_window(c, positive_span(c, rng, win), rng, aug))
            ys.append(label)
    n_blank = int(round(blank_frac * len(xs) / (1 - blank_frac)))
    for _ in range(n_blank):
        picked.append(int(rng.integers(len(clips))))
        c = clips[picked[-1]]
        xs.append(make_window(c, blank_span(c, rng, win), rng, aug))
        ys.append(blank_index)
    return np.stack(xs).astype(np.float32), np.asarray(ys, dtype=np.int64)


def augment_raw(raw: np.ndarray, rng: np.random.Generator, aspect: float, rot_deg: float = 8.0,
                scale: float = 0.08, shift: float = 0.03) -> np.ndarray:
    """Biến đổi hình học nhẹ trên toạ độ ảnh RAW (quanh trung điểm vai), dùng cho luồng thử độ trễ."""
    out = raw.copy()
    t = len(raw)
    blocks = [out[:, s].reshape(t, -1, 3) for s in (L.RAW_POSE, L.RAW_FACE, L.RAW_LEFT, L.RAW_RIGHT)]
    pose = blocks[0]
    ar = np.array([aspect, 1.0], dtype=np.float32)          # xoay trong hệ toạ độ không méo (x × W/H)
    center = pose[:, [L.LEFT_SHOULDER, L.RIGHT_SHOULDER], :2].mean(axis=1, keepdims=True) * ar
    th = np.deg2rad(rng.uniform(-rot_deg, rot_deg))
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], dtype=np.float32)
    s = 1 + rng.uniform(-scale, scale)
    d = rng.uniform(-shift, shift, 2).astype(np.float32)
    for sl, b in zip((L.RAW_POSE, L.RAW_FACE, L.RAW_LEFT, L.RAW_RIGHT), blocks):
        present = np.any(b != 0, axis=2, keepdims=True)
        b[..., :2] = (((b[..., :2] * ar - center) @ rot.T) * s + center + d) / ar
        b *= present
        out[:, sl] = b.reshape(t, -1)
    return out
