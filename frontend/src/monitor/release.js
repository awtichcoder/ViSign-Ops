// Logic hiển thị phần stable/canary (tách riêng để test bằng node --test).

/** "waiting" (chưa đủ mẫu) | "ok" | "noise" (vượt ngưỡng nhưng trong sai số đo, không rollback) | "violated" */
export function checkState(c) {
  if (!c.sufficient) return "waiting";
  if (c.violated) return "violated";
  return c.within_noise ? "noise" : "ok";
}

/** ISO (UTC) -> "YYYY-MM-DD HH:MM:SS" theo giờ của máy */
export function localTime(iso) {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? "" : d.toLocaleString("sv-SE");
}

/** Tiến độ đủ mẫu (0..1): bên ít mẫu hơn, tính cả số phiên. */
export function sampleProgress(c) {
  const n = c.need || {};
  const parts = [
    Math.min(n.stable ?? 0, n.canary ?? 0) / (n.per_side || 1),
    Math.min(n.sessions_stable ?? 0, n.sessions_canary ?? 0) / (n.sessions || 1),
  ];
  return Math.max(0, Math.min(1, Math.min(...parts)));
}

// Kết quả cổng kiểm tra trước phát hành (/api/release -> gate); null khi canary không bật.
export function gateView(gate) {
  if (!gate) return null;
  return { blocked: !gate.allowed, text: gate.reason, when: gate.record?.ts ?? null };
}
