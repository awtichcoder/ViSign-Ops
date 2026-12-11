// Gửi frame camera tới backend CỤC BỘ qua WebSocket, không dồn frame.
//
// Mỗi frame camera:
//   - quá nhịp max_fps          -> bỏ qua (giới hạn tốc độ, không tính là "bỏ")
//   - frame trước chưa gửi xong  -> BỎ (đếm skipped); không xếp hàng trong trình duyệt
//   - còn lại: vẽ lên canvas cỡ cấu hình (giữ tỉ lệ camera) -> JPEG chất lượng q -> [8 byte mốc ms][JPEG]
// Khung hình KHÔNG lật gương (chỉ phần hiển thị được lật bằng CSS), giống lúc trích dữ liệu huấn luyện.
// Phía backend còn một ô chờ độ dài 1: MediaPipe luôn xử lý frame mới nhất.

export const HEADER_BYTES = 8;

/** Kích thước frame gửi đi: rộng theo cấu hình, cao theo tỉ lệ thật của camera. */
export function targetSize(videoWidth, videoHeight, cfgWidth) {
  const width = Math.min(cfgWidth, videoWidth);
  const height = Math.round((width * videoHeight) / videoWidth / 2) * 2;
  return { width, height };
}

/** Ghép mốc thời gian (float64 little-endian) và JPEG thành một gói nhị phân. */
export function packFrame(tsMs, jpegBuffer) {
  const out = new Uint8Array(HEADER_BYTES + jpegBuffer.byteLength);
  new DataView(out.buffer).setFloat64(0, tsMs, true);
  out.set(new Uint8Array(jpegBuffer), HEADER_BYTES);
  return out.buffer;
}

/** Bộ đếm tốc độ trên cửa sổ trượt (mặc định 2.67 s, bằng cửa sổ nhận dạng). */
export class RateMeter {
  constructor(windowMs = 2670) {
    this.windowMs = windowMs;
    this.times = [];
  }
  tick(now) {
    this.times.push(now);
    while (this.times.length && now - this.times[0] > this.windowMs) this.times.shift();
  }
  rate(now) {
    while (this.times.length && now - this.times[0] > this.windowMs) this.times.shift();
    if (this.times.length < 2) return 0;
    return ((this.times.length - 1) * 1000) / (this.times[this.times.length - 1] - this.times[0]);
  }
}

export function median(xs) {
  return percentile(xs, 0.5);
}

/** Phân vị q (0..1) theo phần tử gần nhất, làm tròn 0.1; null nếu rỗng. */
export function percentile(xs, q) {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  const i = q === 0.5 ? Math.floor((s.length - 1) / 2) : Math.min(s.length - 1, Math.round(q * (s.length - 1)));
  return Math.round(s[i] * 10) / 10;
}

export class FrameSender {
  constructor(video, socket, frameCfg, onStats) {
    this.video = video;
    this.socket = socket;
    this.cfg = frameCfg;
    this.onStats = onStats;
    this.busy = false;
    this.lastSent = -Infinity;
    this.skipped = 0;
    this.camera = new RateMeter();
    this.sent = new RateMeter();
    this.running = false;
    this.canvas = null;
    this.encodeMs = []; // thời gian vẽ canvas + nén JPEG (60 frame gần nhất)
    this.e2eMs = []; // GĐ5: chụp frame -> nhận lại tin keypoints của chính frame đó (60 frame gần nhất)
  }

  /** Gọi khi nhận tin keypoints: ts là mốc frame do chính trình duyệt gửi đi (backend gửi lại nguyên giá trị). */
  recordE2E(tsMs, now = performance.now()) {
    const ms = now - tsMs;
    if (!(ms >= 0 && ms < 60000)) return;
    this.e2eMs.push(ms);
    if (this.e2eMs.length > 60) this.e2eMs.shift();
  }

  start() {
    this.running = true;
    const v = this.video;
    const loop = (now) => {
      if (!this.running) return;
      this.onCameraFrame(now);
      if (v.requestVideoFrameCallback) v.requestVideoFrameCallback((t) => loop(t));
      else requestAnimationFrame(loop);
    };
    if (v.requestVideoFrameCallback) v.requestVideoFrameCallback((t) => loop(t));
    else requestAnimationFrame(loop);
    this.statsTimer = setInterval(() => this.report(), 1000);
  }

  stop() {
    this.running = false;
    clearInterval(this.statsTimer);
  }

  onCameraFrame() {
    const now = performance.now();
    this.camera.tick(now);
    if (now - this.lastSent < 1000 / this.cfg.max_fps - 2) return;
    const ws = this.socket;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    if (this.busy || ws.bufferedAmount > 0) {
      this.skipped += 1; // frame trước chưa đi hết: bỏ frame này, không xếp hàng
      return;
    }
    this.busy = true;
    this.lastSent = now;
    this.encodeAndSend(now).finally(() => {
      this.busy = false;
    });
  }

  async encodeAndSend(ts) {
    const v = this.video;
    if (!v.videoWidth) return;
    const { width, height } = targetSize(v.videoWidth, v.videoHeight, this.cfg.width);
    if (!this.canvas || this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas = new OffscreenCanvas(width, height);
      this.ctx = this.canvas.getContext("2d", { alpha: false });
      this.size = { width, height };
    }
    const t0 = performance.now();
    this.ctx.drawImage(v, 0, 0, width, height); // KHÔNG lật
    const blob = await this.canvas.convertToBlob({ type: "image/jpeg", quality: this.cfg.jpeg_quality / 100 });
    const buf = await blob.arrayBuffer();
    this.encodeMs.push(performance.now() - t0);
    if (this.encodeMs.length > 60) this.encodeMs.shift();
    if (this.socket.readyState === WebSocket.OPEN) {
      this.socket.send(packFrame(ts, buf));
      this.sent.tick(performance.now());
    }
  }

  report() {
    const now = performance.now();
    const s = {
      fps_camera: Math.round(this.camera.rate(now) * 10) / 10,
      fps_sent: Math.round(this.sent.rate(now) * 10) / 10,
      skipped: this.skipped,
      encode_ms_p50: median(this.encodeMs),
      e2e_ms_p50: percentile(this.e2eMs, 0.5),
      e2e_ms_p95: percentile(this.e2eMs, 0.95),
      width: this.size?.width,
      height: this.size?.height,
    };
    this.onStats?.(s);
    if (this.socket.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify({ type: "client_stats", ...s }));
  }
}
