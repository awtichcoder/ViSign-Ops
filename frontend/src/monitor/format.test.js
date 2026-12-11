import assert from "node:assert/strict";
import test from "node:test";

import { compact, ms, pct, sparkPoints, usd } from "./format.js";

test("định dạng số trên dashboard", () => {
  assert.equal(ms(null), "–");
  assert.equal(ms(12.345), "12.3 ms");
  assert.equal(ms(1523.4), "1523 ms");
  assert.equal(pct(0.305), "30.5%");
  assert.equal(compact(12900), "12.9K");
  assert.equal(compact(2_500_000), "2.5M");
  assert.equal(usd(0), "$0");
  assert.equal(usd(0.000123), "$0.000123");
});

test("sparkline bỏ điểm null, trục y từ 0", () => {
  assert.deepEqual(sparkPoints([null, 5], 100, 20), []);
  const pts = sparkPoints([0, null, 10], 100, 20, 0);
  assert.equal(pts.length, 2);
  assert.deepEqual([pts[0].x, pts[0].y, pts[1].x, pts[1].y], [0, 20, 100, 0]);
});
