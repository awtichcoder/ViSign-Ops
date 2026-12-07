import { useEffect, useRef } from "react";

// Nối điểm tay MediaPipe (21 điểm) và thân trên (pose 0..24)
const HAND = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];
const POSE = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24]];

function drawSkeleton(ctx, flat, edges, w, h, color, radius) {
  if (!flat) return;
  const pt = (i) => [flat[2 * i] * w, flat[2 * i + 1] * h];
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 2;
  for (const [a, b] of edges) {
    if (2 * b + 1 >= flat.length) continue;
    const [x1, y1] = pt(a);
    const [x2, y2] = pt(b);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }
  for (let i = 0; i < flat.length / 2; i++) {
    const [x, y] = pt(i);
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.fill();
  }
}

/** Vẽ keypoint backend trả về lên trên video. Canvas lật cùng video (CSS), nên vẽ theo tọa độ gốc. */
export default function Overlay({ keypoints, width, height }) {
  const ref = useRef(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, c.width, c.height);
    if (!keypoints) return;
    const pose = keypoints.pose ? keypoints.pose.slice(0, 50) : null;
    drawSkeleton(ctx, pose, POSE, c.width, c.height, keypoints.valid ? "rgba(255,255,255,0.7)" : "rgba(255,120,120,0.7)", 2);
    drawSkeleton(ctx, keypoints.left_hand, HAND, c.width, c.height, "#3fb6a8", 3);
    drawSkeleton(ctx, keypoints.right_hand, HAND, c.width, c.height, "#f2a541", 3);
  }, [keypoints]);
  return <canvas ref={ref} className="overlay mirrored" width={width || 640} height={height || 360} />;
}
