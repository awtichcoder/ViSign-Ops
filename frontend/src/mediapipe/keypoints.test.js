// node --test src/mediapipe/
import assert from "node:assert/strict";
import test from "node:test";

import { FACE_N, HAND_N, POSE_N, holisticOptions, rawCounts, toKeypointMessage } from "./keypoints.js";

const pts = (n, base = 0.1) => Array.from({ length: n }, (_, i) => ({ x: base + i * 1e-3, y: 0.5, z: -0.0123456789 }));

test("cắt pose 33 -> 25, mặt 478 -> 468, làm tròn 5 chữ số", () => {
  const res = { poseLandmarks: [pts(33)], faceLandmarks: [pts(478)], leftHandLandmarks: [pts(21)], rightHandLandmarks: [] };
  const m = toKeypointMessage(res, 1000.4, 16 / 9);
  assert.equal(m.pose.length, POSE_N * 3);
  assert.equal(m.face.length, FACE_N * 3);
  assert.equal(m.left_hand.length, HAND_N * 3);
  assert.equal(m.right_hand, null); // không phát hiện -> null (backend điền 0)
  assert.equal(m.ts, 1000);
  assert.equal(m.pose[2], -0.01235);
  assert.deepEqual(rawCounts(res), { pose: 33, face: 478, left_hand: 21, right_hand: 0 });
});

test("thiếu khối hoặc danh sách rỗng -> null", () => {
  const m = toKeypointMessage({ poseLandmarks: [], faceLandmarks: [[]], leftHandLandmarks: undefined, rightHandLandmarks: [] }, 0, 1);
  assert.equal(m.pose, null);
  assert.equal(m.face, null);
  assert.equal(m.left_hand, null);
});

test("tùy chọn giống bản Python", () => {
  const o = holisticOptions("/m.task", "CPU");
  assert.equal(o.runningMode, "VIDEO");
  assert.equal(o.minHandLandmarksConfidence, 0.5);
  assert.equal(o.baseOptions.delegate, "CPU");
});
