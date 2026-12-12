import assert from "node:assert/strict";
import test from "node:test";

import { checkState, gateView, localTime, sampleProgress } from "./release.js";

test("trạng thái ngưỡng canary", () => {
  assert.equal(checkState({ sufficient: false, violated: false }), "waiting");
  assert.equal(checkState({ sufficient: true, violated: false }), "ok");
  assert.equal(checkState({ sufficient: true, violated: true }), "violated");
  assert.equal(checkState({ sufficient: true, violated: false, within_noise: true }), "noise");
});

test("giờ trong nhật ký rollback theo giờ máy", () => {
  const d = new Date(2026, 11, 12, 13, 0, 55);
  assert.equal(localTime(d.toISOString()), "2026-12-12 13:00:55");
  assert.equal(localTime(undefined), "");
});

test("tiến độ đủ mẫu lấy bên ít mẫu hơn, tính cả số phiên", () => {
  const need = { per_side: 20, stable: 200, canary: 10, sessions: 3, sessions_stable: 30, sessions_canary: 3 };
  assert.equal(sampleProgress({ need }), 0.5);
  assert.equal(sampleProgress({ need: { ...need, canary: 40, sessions_canary: 1 } }), 1 / 3);
  assert.equal(sampleProgress({ need: { ...need, canary: 400 } }), 1);
  assert.equal(sampleProgress({}), 0);
});

test("cổng phát hành: hiện lý do khi canary bị chặn", () => {
  assert.equal(gateView(null), null);
  const v = gateView({ allowed: false, reason: "chưa qua cổng phát hành", record: null });
  assert.deepEqual(v, { blocked: true, text: "chưa qua cổng phát hành", when: null });
  assert.equal(gateView({ allowed: true, reason: "đạt", record: { ts: "2026-12-12T00:00:00+00:00" } }).blocked, false);
});
