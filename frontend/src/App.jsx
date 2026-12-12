import { useCallback, useEffect, useRef, useState } from "react";

import Overlay from "./components/Overlay.jsx";
import { FrameSender } from "./live/sender.js";

const LOOPBACK = new Set(["127.0.0.1", "localhost", "[::1]", "::1"]);
const SOURCE_LABEL = { llm: "LLM", cache: "cache", single: "1 gloss", fallback: "dự phòng" };
// cùng thứ tự với backend/live/pipeline.py STAGES
const STAGE_LABEL = {
  wait: "chờ trong ô (độ dài 1)",
  decode: "giải mã JPEG",
  mediapipe: "MediaPipe",
  validate: "xác thực keypoint",
  features: "chuẩn hóa cửa sổ",
  model: "mô hình nhận dạng",
  ws_queue: "chờ gửi WebSocket",
  ws_send: "gửi WebSocket",
  backend_total: "tổng ở backend",
};

function speak(text, voice) {
  if (!("speechSynthesis" in window) || !text) return;
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "vi-VN";
  if (voice) u.voice = voice;
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(u);
}

function useVietnameseVoice() {
  const [voice, setVoice] = useState(null);
  useEffect(() => {
    if (!("speechSynthesis" in window)) return;
    const pick = () => setVoice(window.speechSynthesis.getVoices().find((v) => v.lang?.toLowerCase().startsWith("vi")) || null);
    pick();
    window.speechSynthesis.addEventListener("voiceschanged", pick);
    return () => window.speechSynthesis.removeEventListener("voiceschanged", pick);
  }, []);
  return voice;
}

export default function App() {
  const videoRef = useRef(null);
  const wsRef = useRef(null);
  const senderRef = useRef(null);
  const streamRef = useRef(null);
  const [config, setConfig] = useState(null);
  const [status, setStatus] = useState("idle"); // idle | starting | live | error
  const [error, setError] = useState("");
  const [keypoints, setKeypoints] = useState(null);
  const [pending, setPending] = useState([]);
  const [sentences, setSentences] = useState([]);
  const [serverStats, setServerStats] = useState(null);
  const [clientStats, setClientStats] = useState(null);
  const [speakOn, setSpeakOn] = useState(true);
  const [warning, setWarning] = useState("");
  const [alerts, setAlerts] = useState([]); // GĐ5: cảnh báo đang bật (đẩy từ backend)
  const voice = useVietnameseVoice();
  const speakRef = useRef(speakOn);
  speakRef.current = speakOn;

  const [release, setRelease] = useState(null);     // GĐ6: phiên bản router gán cho phiên này

  useEffect(() => {
    fetch("/api/config")
      .then((r) => r.json())
      .then(setConfig)
      .catch(() => setError("Không kết nối được backend. Chạy: python -m backend.live"));
  }, []);

  // số liệu cho kiểm thử tự động (tools/live_e2e.py)
  useEffect(() => {
    window.__visign = { serverStats, clientStats, sentences, pending, status };
  }, [serverStats, clientStats, sentences, pending, status]);

  const onMessage = useCallback((ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === "keypoints") {
      senderRef.current?.recordE2E(m.ts);
      setKeypoints(m);
    }
    else if (m.type === "hello") setRelease(m.release ? { name: m.release, version: m.version } : null);
    else if (m.type === "gloss") setPending((p) => [...p, m]);
    else if (m.type === "sentence") {
      setPending([]);
      setSentences((s) => [{ ...m, id: Date.now() + Math.random() }, ...s].slice(0, 20));
      if (speakRef.current) speak(m.sentence_vi, voice);
    } else if (m.type === "stats") setServerStats(m);
    else if (m.type === "warning") setWarning(m.message);
    else if (m.type === "alert") {
      setAlerts((xs) => (m.state === "firing" ? [...xs.filter((x) => x.rule !== m.rule), m] : xs.filter((x) => x.rule !== m.rule)));
    }
  }, [voice]);

  const stop = useCallback(() => {
    senderRef.current?.stop();
    wsRef.current?.close();
    streamRef.current?.getTracks().forEach((t) => t.stop());
    senderRef.current = wsRef.current = streamRef.current = null;
    setKeypoints(null);
    setStatus("idle");
  }, []);

  const start = useCallback(async () => {
    if (!config) return;
    setError("");
    setWarning("");
    setStatus("starting");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      const v = videoRef.current;
      v.srcObject = stream;
      await v.play();
      const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;
      ws.onmessage = onMessage;
      ws.onclose = (e) => {
        if (e.code === 1013 || e.code === 1008) setError(e.reason || "Backend từ chối kết nối");
        senderRef.current?.stop();
        setStatus((s) => (s === "live" ? "idle" : s));
      };
      ws.onopen = () => {
        const sender = new FrameSender(v, ws, config.frame, setClientStats);
        senderRef.current = sender;
        sender.start();
        setStatus("live");
      };
    } catch (e) {
      setError(`Không mở được camera: ${e.message}`);
      setStatus("error");
    }
  }, [config, onMessage]);

  useEffect(() => {
    if (config && new URLSearchParams(location.search).has("autostart")) start();
  }, [config]); // eslint-disable-line react-hooks/exhaustive-deps

  const endSentence = () => wsRef.current?.send(JSON.stringify({ type: "end_sentence" }));

  useEffect(() => {
    const onKey = (e) => {
      if (e.code === "Enter" && status === "live") endSentence();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [status]);

  const local = LOOPBACK.has(location.hostname);
  const s = serverStats || {};
  const c = clientStats || {};
  const latest = sentences[0];

  return (
    <div className="app">
      <header>
        <h1>ViSign</h1>
        <span className="sub">Ngôn ngữ ký hiệu tiếng Việt (miền Nam) → tiếng Việt</span>
        <a className="sub" href="/monitor.html">Giám sát</a>
        {config && (
          <span className={`badge ${config.llm_backend === "mock" ? "warn" : "ok"}`}
                title={`model ${config.llm_model} · prompt ${config.prompt_version} · xác thực ${config.validation_level}`}>
            LLM: {config.llm_backend === "mock" ? "MOCK (ghép theo luật giả lập)" : config.llm_model}
          </span>
        )}
      </header>

      {!local && (
        <p className="alert">
          Trang không mở từ máy cục bộ. Frame camera chỉ an toàn khi trình duyệt và backend cùng chạy trên máy này.
        </p>
      )}
      {error && <p className="alert">{error}</p>}
      {warning && <p className="note">{warning}</p>}
      {alerts.map((x) => (
        <p key={x.rule} className={x.severity === "critical" ? "alert" : "note"} role="status">
          <strong>{x.severity === "critical" ? "▲ Nghiêm trọng" : "● Cảnh báo"}:</strong> {x.message}
          {x.detail ? <span className="muted"> ({x.detail})</span> : null} · <a href="/monitor.html">dashboard</a>
        </p>
      ))}

      <main>
        <section className="stage">
          <div className="video-box">
            <video ref={videoRef} className="mirrored" playsInline muted />
            <Overlay keypoints={keypoints} width={c.width} height={c.height} />
            {status !== "live" && (
              <div className="video-placeholder">
                <button className="primary" onClick={start} disabled={!config || status === "starting"}>
                  {status === "starting" ? "Đang mở camera…" : "Bật camera"}
                </button>
                <p>Frame chỉ gửi tới backend trên máy này (127.0.0.1), không lưu xuống đĩa.</p>
              </div>
            )}
          </div>
          <div className="controls">
            <button onClick={endSentence} disabled={status !== "live" || pending.length === 0}>Kết thúc câu (Enter)</button>
            <label>
              <input type="checkbox" checked={speakOn} onChange={(e) => setSpeakOn(e.target.checked)} /> Đọc thành tiếng
              {speakOn && !voice && <span className="muted"> (máy chưa có giọng tiếng Việt)</span>}
            </label>
            {status === "live" && <button onClick={stop}>Tắt camera</button>}
          </div>
        </section>

        <section className="panel">
          <h2>Đang ký</h2>
          <div className="chips" aria-live="polite">
            {pending.length === 0 && <span className="muted">Chưa có gloss. Câu tự kết thúc khi dừng ký 1,5 giây.</span>}
            {pending.map((g, i) => (
              <span key={i} className={`chip ${g.uncertain ? "uncertain" : ""}`} title={`độ tin cậy ${g.confidence}`}>
                {g.gloss}
                <small>{Math.round(g.confidence * 100)}%</small>
              </span>
            ))}
          </div>

          <h2>Câu</h2>
          {latest ? (
            <div className="sentence-main" aria-live="polite">
              <p className="sentence">{latest.sentence_vi}</p>
              <p className="meta">
                {latest.glosses.map((g) => (
                  <span key={g} className={latest.uncertain_glosses.includes(g) ? "uncertain" : ""}>{g} </span>
                ))}
                · {SOURCE_LABEL[latest.source] || latest.source} · tin cậy {Math.round(latest.confidence * 100)}%
                <button className="link" onClick={() => speak(latest.sentence_vi, voice)}>đọc lại</button>
              </p>
            </div>
          ) : (
            <p className="muted">Chưa có câu.</p>
          )}
          <ol className="history">
            {sentences.slice(1).map((x) => (
              <li key={x.id}>{x.sentence_vi} <span className="muted">({SOURCE_LABEL[x.source] || x.source})</span></li>
            ))}
          </ol>
        </section>
      </main>

      <footer className="stats">
        <Stat label="FPS camera" value={c.fps_camera} />
        <Stat label="FPS gửi" value={c.fps_sent} />
        <Stat label="FPS xử lý" value={s.fps_processed} />
        <Stat label="MediaPipe p50" value={s.mediapipe_ms_p50} unit="ms" />
        <Stat label="Đầu-cuối p95" value={c.e2e_ms_p95} unit="ms" />
        <Stat label="Frame bỏ (backend)" value={s.frames_dropped} />
        <Stat label="Frame bỏ (trình duyệt)" value={c.skipped} />
        <Stat label="Keypoint bị loại" value={s.keypoint_total ? `${Math.round((100 * s.keypoint_rejected) / s.keypoint_total)}%` : "–"} />
        {release ? (
          <Stat label={release.name === "canary" ? "Phiên bản (CANARY)" : "Phiên bản"} value={release.version} />
        ) : (
          config && <Stat label="Mô hình" value={config.model} />
        )}
      </footer>
      <details className="stages">
        <summary>Thời gian từng bước (ms, p50 / p95)</summary>
        <table>
          <tbody>
            <tr><td>nén JPEG (trình duyệt)</td><td>{c.encode_ms_p50 ?? "–"}</td><td /></tr>
            {Object.entries(STAGE_LABEL).map(([k, label]) => {
              const v = s.stages_ms?.[k];
              return (
                <tr key={k}><td>{label}</td><td>{v ? v.p50 : "–"}</td><td>{v ? v.p95 : ""}</td></tr>
              );
            })}
          </tbody>
        </table>
      </details>
    </div>
  );
}

function Stat({ label, value, unit }) {
  return (
    <div className="stat">
      <span className="stat-label">{label}</span>
      <span className="stat-value">{value ?? "–"}{value != null && unit ? ` ${unit}` : ""}</span>
    </div>
  );
}
