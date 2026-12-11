// Định dạng số cho dashboard giám sát (tách riêng để test bằng node --test).

export const DASH = "–";

export function ms(v, digits = null) {
  if (v == null || Number.isNaN(v)) return DASH;
  const d = digits ?? (v >= 100 ? 0 : 1);
  return `${v.toFixed(d)} ms`;
}

export function pct(v, digits = 1) {
  if (v == null || Number.isNaN(v)) return DASH;
  return `${(v * 100).toFixed(digits)}%`;
}

export function num(v, digits = 0) {
  if (v == null || Number.isNaN(v)) return DASH;
  return Number(v).toLocaleString("vi-VN", { maximumFractionDigits: digits, minimumFractionDigits: 0 });
}

export function compact(v) {
  if (v == null || Number.isNaN(v)) return DASH;
  const a = Math.abs(v);
  if (a >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
  if (a >= 1e4) return `${(v / 1e3).toFixed(1)}K`;
  return num(v);
}

export function usd(v) {
  if (v == null || Number.isNaN(v)) return DASH;
  if (v === 0) return "$0";
  return v < 0.01 ? `$${v.toFixed(6)}` : `$${v.toFixed(4)}`;
}

/** Điểm (x, y) cho sparkline: bỏ điểm null, trục y từ 0 (hoặc min nếu cho phép) tới max. */
export function sparkPoints(values, width, height, pad = 3) {
  const pts = values.map((v, i) => [i, v]).filter(([, v]) => v != null && !Number.isNaN(v));
  if (pts.length < 2) return [];
  const max = Math.max(...pts.map(([, v]) => v)) || 1;
  const n = values.length - 1 || 1;
  return pts.map(([i, v]) => ({
    i,
    v,
    x: pad + (i / n) * (width - 2 * pad),
    y: height - pad - (v / max) * (height - 2 * pad),
  }));
}
