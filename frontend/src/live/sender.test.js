import assert from "node:assert/strict";
import test from "node:test";

import { HEADER_BYTES, RateMeter, packFrame, targetSize, median } from "./sender.js";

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
