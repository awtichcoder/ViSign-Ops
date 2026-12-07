// Trang kiểm thử so khớp: nhận ĐÚNG các frame mà bản Python đã xử lý (RGBA thô từ server cục bộ,
// cùng mốc thời gian), chạy HolisticLandmarker bản web, gửi keypoint về server để so sánh.
// Chạy bởi tools/mediapipe_parity.py (qua frontend/parity/run_web.mjs). Không dùng trong sản phẩm.
import { FilesetResolver, HolisticLandmarker } from "../node_modules/@mediapipe/tasks-vision/vision_bundle.mjs";
import { holisticOptions, rawCounts, toKeypointMessage } from "../src/mediapipe/keypoints.js";

const logEl = document.getElementById("log");
const log = (msg) => {
  console.log(msg);
  logEl.textContent += "\n" + msg;
};

function webglInfo() {
  try {
    const gl = new OffscreenCanvas(1, 1).getContext("webgl2");
    if (!gl) return "không có WebGL2";
    const ext = gl.getExtension("WEBGL_debug_renderer_info");
    return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  } catch (e) {
    return "lỗi: " + e;
  }
}

async function post(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
}

async function main() {
  const params = new URLSearchParams(location.search);
  const delegates = (params.get("delegates") || "CPU,GPU").split(",");
  const fileset = await FilesetResolver.forVisionTasks("../node_modules/@mediapipe/tasks-vision/wasm");
  const videos = await (await fetch("/api/videos")).json();
  const env = { userAgent: navigator.userAgent, webgl: webglInfo(), hardwareConcurrency: navigator.hardwareConcurrency };
  log(`trình duyệt: ${env.userAgent}\nWebGL: ${env.webgl}`);

  for (const delegate of delegates) {
    for (const v of videos) {
      let lm;
      try {
        lm = await HolisticLandmarker.createFromOptions(fileset, holisticOptions("/models/mediapipe/holistic_landmarker.task", delegate));
      } catch (e) {
        log(`[${delegate}] ${v.id}: không tạo được landmarker: ${e}`);
        await post("/api/result", { video: v.id, delegate, error: String(e), env });
        continue;
      }
      const frames = [], counts = [], times = [];
      for (let i = 0; i < v.n; i++) {
        const buf = await (await fetch(`/api/frame?v=${encodeURIComponent(v.id)}&i=${i}`)).arrayBuffer();
        const img = new ImageData(new Uint8ClampedArray(buf), v.w, v.h);
        const t0 = performance.now();
        const res = lm.detectForVideo(img, v.ts[i]);
        times.push(performance.now() - t0);
        frames.push(toKeypointMessage(res, v.ts[i], v.w / v.h));
        counts.push(rawCounts(res));
      }
      lm.close();
      await post("/api/result", { video: v.id, delegate, frames, counts, times_ms: times, env });
      log(`[${delegate}] ${v.id}: ${v.n} frame, TB ${(times.reduce((a, b) => a + b, 0) / v.n).toFixed(1)} ms/frame`);
    }
  }
}

main()
  .then(() => { window.__parityDone = "ok"; log("XONG"); })
  .catch((e) => { window.__parityDone = "error: " + e; log("LỖI: " + e + "\n" + (e.stack || "")); });
