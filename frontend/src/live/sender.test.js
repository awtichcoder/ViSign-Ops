import assert from "node:assert/strict";
import test from "node:test";

import { FrameSender, HEADER_BYTES, RateMeter, packFrame, percentile, targetSize, median } from "./sender.js";

test("gói frame: 8 byte mốc ms (float64 LE) + JPEG", () => {
  const jpeg = new Uint8Array([0xff, 0xd8, 0xff, 0xd9]).buffer;
  const out = packFrame(1234.5, jpeg);
  assert.equal(out.byteLength, HEADER_BYTES + 4);
  assert.equal(new DataView(out).getFloat64(0, true), 1234.5);
  assert.deepEqual([...new Uint8Array(out, HEADER_BYTES)], [0xff, 0xd8, 0xff, 0xd9]);
});

test("kích thước gửi giữ tỉ lệ camera", () => {
  assert.deepEqual(targetSize(1280, 720, 640), { width: 640, height: 360 });
  assert.deepEqual(targetSize(640, 480, 640), { width: 640, height: 480 });
  assert.deepEqual(targetSize(320, 240, 640), { width: 320, height: 240 }); // không phóng to
});

test("đo tốc độ trên cửa sổ trượt", () => {
  const m = new RateMeter(1000);
  for (let t = 0; t <= 1000; t += 100) m.tick(t);
  assert.equal(Math.round(m.rate(1000)), 10);
  assert.equal(m.rate(5000), 0);
});

test("trung vị thời gian nén", () => {
  assert.equal(median([]), null);
  assert.equal(median([5, 1, 3]), 3);
  assert.equal(median([4, 1, 3, 2]), 2);
});

test("phân vị và đo độ trễ đầu-cuối ở trình duyệt", () => {
  assert.equal(percentile([], 0.95), null);
  assert.equal(percentile([10, 20, 30, 40, 1000], 0.95), 1000);
  const fs = new FrameSender(null, null, { max_fps: 15 }, null);
  fs.recordE2E(100, 250);
  fs.recordE2E(100, 50); // mốc tương lai (đồng hồ lệch): bỏ
  for (let i = 0; i < 100; i++) fs.recordE2E(0, 10);
  assert.equal(fs.e2eMs.length, 60); // chỉ giữ 60 frame gần nhất
  assert.ok(fs.e2eMs.every((x) => x === 10));
});
