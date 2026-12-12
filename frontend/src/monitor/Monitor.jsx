// Dashboard giám sát GĐ5: đọc /api/monitor mỗi giây, mốc so sánh từ /api/monitor/baselines.
// Số liệu chi tiết từng span xem ở Arize Phoenix (link ở đầu trang).
import { useEffect, useMemo, useState } from "react";

import { DASH, compact, ms, num, pct, sparkPoints, usd } from "./format.js";
import Release from "./Release.jsx";

const WINDOWS = [
  [30, "30 giây"],
  [60, "1 phút"],
  [300, "5 phút"],
  [900, "15 phút"],
];

// cùng thứ tự với backend/live/pipeline.py STAGES
const STAGES = [
  ["wait", "chờ trong ô (độ dài 1)"],
  ["decode", "giải mã JPEG"],
  ["mediapipe", "MediaPipe"],
  ["validate", "xác thực keypoint"],
  ["features", "chuẩn hóa cửa sổ"],
  ["model", "mô hình nhận dạng"],
  ["ws_queue", "chờ gửi WebSocket"],
  ["ws_send", "gửi WebSocket"],
  ["backend_total", "tổng ở backend"],
];

const SOURCE_LABEL = { llm: "LLM", cache: "cache", single: "1 gloss", fallback: "dự phòng" };

export default function Monitor() {
  const [win, setWin] = useState(60);
  const [snap, setSnap] = useState(null);
  const [base, setBase] = useState(null);
  const [err, setErr] = useState("");

  useEffect(() => {
    fetch("/api/monitor/baselines").then((r) => r.json()).then(setBase).catch(() => setBase({}));
  }, []);

  useEffect(() => {
    let alive = true;
    const load = () =>
      fetch(`/api/monitor?window=${win}`)
        .then((r) => r.json())
        .then((d) => {
          if (alive) {
            setSnap(d);
            setErr("");
          }
        })
        .catch(() => alive && setErr("Không kết nối được backend. Chạy: python -m backend.live"));
    load();
    const t = setInterval(load, 1000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [win]);

  // cho ảnh chụp tự động (tools/monitor_screenshot.py)
  useEffect(() => {
    window.__visignMonitor = snap;
  }, [snap]);

  if (!snap) return <div className="mon"><p className="muted">{err || "Đang tải…"}</p></div>;

  const L = snap.labels || {};
  const hist = snap.history || [];
  const wb = base?.webcam;
  const fb = base?.live_e2e;
  const parity = (base?.parity || []).filter((p) => p.impl.startsWith("python"));
  const lat = snap.latency || {};
  const st = snap.stages || {};
  const c = snap.compose || {};
  const tok = snap.tokens || {};
  const daily = (snap.alerts?.rules || []).find((r) => r.id === "daily_tokens");
  const dailyRule = snap.alerts?.thresholds?.daily_tokens;

  return (
    <div className="mon viz-root">
      <header>
        <h1>ViSign · Giám sát</h1>
        <a href="/">← trang live</a>
        <span className="spacer" />
        {snap.phoenix?.enabled ? (
          snap.phoenix.up ? (
            <a className="pill ok" href={snap.phoenix.url} target="_blank" rel="noreferrer">
              ● Phoenix (trace từng span) · project {snap.phoenix.project}
            </a>
          ) : (
            <span className="pill warn" title="python -m tools.phoenix_local">
              ○ Phoenix chưa chạy: <code>python -m tools.phoenix_local</code>
            </span>
          )
        ) : (
          <span className="pill">tracing tắt</span>
        )}
      </header>

      <div className="labels">
        <Chip k="phiên bản (stable)" v={L["visign.version"]} />
        {L["release.canary"] && <Chip k={`canary ${L["release.canary_percent"]}%`} v={L["release.canary"]} />}
        <Chip k="LLM" v={L["llm.backend"] === "mock" ? "MOCK" : L["llm.model"]} warn={L["llm.backend"] === "mock"} />
        <Chip k="xác thực" v={L["validation.level"]} />
        <Chip k="frame" v={L["frame.config.width"] ? `${L["frame.config.width"]}×${L["frame.config.height"]} q${L["frame.config.jpeg_quality"]} ≤${L["frame.config.max_fps"]} FPS` : null} />
        <Chip k="phiên live" v={snap.session_active ? `${snap.sessions_active || 1} đang chạy` : "không có"} />
      </div>

      <div className="filters" role="group" aria-label="Cửa sổ thời gian">
        <span className="muted">Cửa sổ</span>
        {WINDOWS.map(([w, label]) => (
          <button key={w} className={w === win ? "on" : ""} onClick={() => setWin(w)} aria-pressed={w === win}>
            {label}
          </button>
        ))}
        <span className="muted">· cập nhật mỗi giây · chạy {Math.round(snap.uptime_s)} s</span>
      </div>

      <Alerts alerts={snap.alerts} />

      <Release />

      <h2>Độ trễ và FPS</h2>
      <div className="tiles">
        <Tile label="Đầu-cuối frame p95" value={ms(lat.frame_e2e_ms?.p95)} sub={`p50 ${ms(lat.frame_e2e_ms?.p50)} · n ${num(lat.frame_e2e_ms?.n)}`}
              base={baseLine([["webcam", wb?.stages_ms?.backend_total?.p95, "ms"], ["camera giả", fb?.stages_ms?.backend_total?.p95, "ms"]])}
              series={hist.map((h) => h.frame_e2e_p95)} unit="ms" />
        <Tile label="Đầu-cuối trình duyệt p95" value={ms(lat.client_e2e_ms?.p95)} sub="chụp frame → nhận lại keypoints"
              series={hist.map((h) => h.client_e2e_p95)} unit="ms" />
        <Tile label="Ghép câu p95" value={ms(lat.sentence_e2e_ms?.p95)} sub={`kết thúc câu → có câu · n ${num(lat.sentence_e2e_ms?.n)}`} />
        <Tile label="MediaPipe p50" value={ms(st.mediapipe?.p50)} sub={`p95 ${ms(st.mediapipe?.p95)}`}
              base={baseLine([["webcam", wb?.stages_ms?.mediapipe?.p50, "ms"], ...parity.filter((p) => p.resolution === "1280x720").map((p) => ["parity 1280×720", p.mediapipe_ms_p50, "ms"])])}
              series={hist.map((h) => h.mediapipe_p50)} unit="ms" />
        <Tile label="FPS xử lý" value={num(snap.fps?.processed, 1)} sub={`nhận ${num(snap.fps?.received, 1)} · camera ${num(snap.fps?.client_camera, 1)} · gửi ${num(snap.fps?.client_sent, 1)}`}
              base={baseLine([["webcam", wb?.fps_processed, ""], ["camera giả", fb?.fps_processed, ""]])}
              series={hist.map((h) => h.fps_processed)} unit="FPS" />
        <Tile label="Frame bị bỏ (backend)" value={pct(snap.frames?.drop_rate)} sub={`${num(snap.frames?.dropped)}/${num(snap.frames?.received)} · trình duyệt bỏ ${num(snap.frames?.browser_skipped)}`}
              base={baseLine([["webcam", wb?.drop_rate, "%"], ["camera giả", fb?.drop_rate, "%"]])}
              series={hist.map((h) => h.drop_rate)} unit="%" />
      </div>

      <h2>Thời gian từng bước (ms)</h2>
      <table className="grid">
        <thead>
          <tr>
            <th>bước</th><th className="r">p50</th><th className="r">p95</th><th className="r">n</th>
            <th className="r">mốc webcam p50 / p95</th><th className="r">mốc camera giả p50 / p95</th>
          </tr>
        </thead>
        <tbody>
          {STAGES.map(([k, label]) => (
            <tr key={k}>
              <td>{label}</td>
              <td className="r">{fmt(st[k]?.p50)}</td>
              <td className="r">{fmt(st[k]?.p95)}</td>
              <td className="r muted">{num(st[k]?.n)}</td>
              <td className="r muted">{pair(wb?.stages_ms?.[k])}</td>
              <td className="r muted">{pair(fb?.stages_ms?.[k])}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {parity.length > 0 && (
        <p className="muted small">
          Mốc MediaPipe Python CPU (parity, video QIPEDC):{" "}
          {parity.map((p) => `${p.resolution}: p50 ${p.mediapipe_ms_p50} / p95 ${p.mediapipe_ms_p95} ms`).join(" · ")}.
          {wb && ` Webcam: ${wb.source}, phiên ${wb.session || "?"} (${wb.frame_config || ""}).`}
        </p>
      )}

      <h2>Ghép câu (LLM)</h2>
      <div className="tiles">
        <Tile label="Pass schema lần đầu" value={pct(c.first_pass_rate)} sub={`${num(c.llm_sentences)} câu gọi LLM / ${num(c.sentences)} câu`} />
        <Tile label="Retry mỗi câu" value={num(c.retries_per_sentence, 2)} sub={`tổng ${num(c.retries_total)} retry`} />
        <Tile label="Lỗi format / semantic / gọi" value={`${num(c.errors?.format)} / ${num(c.errors?.semantic)} / ${num(c.errors?.call)}`} sub="theo từng lần thử" />
        <Tile label="Fallback" value={pct(c.fallback_rate)} sub={`chuỗi liên tiếp hiện tại: ${num(c.fallback_streak)}`} />
        <Tile label="Cache hit" value={pct(c.cache_hit_rate)} sub="trên câu ≥ 2 gloss" />
        <Tile label="Nguồn câu" value={Object.entries(c.sources || {}).map(([k, v]) => `${SOURCE_LABEL[k] || k} ${v}`).join(" · ") || DASH} small />
      </div>
      {c.error_types && Object.keys(c.error_types).length > 0 && (
        <table className="grid narrow">
          <thead><tr><th>loại lỗi (từ lúc khởi động)</th><th className="r">số lần</th></tr></thead>
          <tbody>
            {Object.entries(c.error_types).map(([k, v]) => (
              <tr key={k}><td><code>{k}</code></td><td className="r">{num(v)}</td></tr>
            ))}
          </tbody>
        </table>
      )}

      <h2>Token và chi phí</h2>
      <div className="tiles">
        <Tile label="Token vào / ra" value={`${compact(tok.input)} / ${compact(tok.output)}`} sub="trong cửa sổ" />
        <Tile label="Token mỗi câu" value={tok.per_sentence ? `${num(tok.per_sentence.input, 1)} / ${num(tok.per_sentence.output, 1)}` : DASH}
              sub={tok.per_llm_sentence ? `câu gọi LLM: ${num(tok.per_llm_sentence.input, 1)} / ${num(tok.per_llm_sentence.output, 1)}` : "vào / ra"} />
        <Tile label="Chi phí ước tính mỗi câu" value={usd(tok.per_sentence?.cost_usd)}
              sub={priceText(tok.price)} />
        <Tile label="Token hôm nay" value={compact((tok.today?.input || 0) + (tok.today?.output || 0))}
              sub={`${num(tok.today?.calls)} lần gọi · ${usd(tok.today?.cost_usd)}${dailyRule ? ` · ngưỡng ${compact(dailyRule)}` : ""}`}
              meter={dailyRule ? ((tok.today?.input || 0) + (tok.today?.output || 0)) / dailyRule : null}
              meterLabel={daily?.description} />
      </div>

      <h2>Quy tắc cảnh báo</h2>
      <table className="grid">
        <thead><tr><th>id</th><th>mức</th><th>điều kiện</th><th className="r">đã bật</th><th>trạng thái</th></tr></thead>
        <tbody>
          {(snap.alerts?.rules || []).map((r) => (
            <tr key={r.id}>
              <td><code>{r.id}</code></td>
              <td><Severity s={r.severity} /></td>
              <td>{r.description}</td>
              <td className="r">{num(r.fired)}</td>
              <td>{r.active ? <strong>đang bật</strong> : <span className="muted">bình thường</span>}</td>
            </tr>
          ))}
        </tbody>
      </table>

      <h2>Nhật ký cảnh báo</h2>
      {(snap.alerts?.recent || []).length === 0 ? (
        <p className="muted">Chưa có cảnh báo nào từ lúc khởi động. Log JSON: <code>logs/alerts.jsonl</code>.</p>
      ) : (
        <table className="grid">
          <thead><tr><th>thời điểm</th><th>id</th><th>trạng thái</th><th>giá trị</th><th>chi tiết</th></tr></thead>
          <tbody>
            {snap.alerts.recent.map((e, i) => (
              <tr key={i}>
                <td className="muted">{e.ts?.slice(11, 23)}</td>
                <td><code>{e.rule}</code></td>
                <td>{e.state === "firing" ? <Severity s={e.severity} text="bật" /> : "tắt"}</td>
                <td>{e.value == null ? DASH : num(e.value, 2)}</td>
                <td className="muted">{e.detail}{e.duration_s != null ? ` · kéo dài ${e.duration_s} s` : ""}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}

function fmt(v) {
  return v == null ? DASH : v >= 100 ? v.toFixed(0) : v.toFixed(1);
}

function pair(x) {
  return x ? `${fmt(x.p50)} / ${fmt(x.p95)}` : DASH;
}

function baseLine(items) {
  const parts = items.filter(([, v]) => v != null).map(([k, v, u]) => `${k} ${u === "%" ? pct(v, 0) : `${fmt(v)}${u ? ` ${u}` : ""}`}`);
  return parts.length ? `mốc: ${parts.join(" · ")}` : null;
}

function priceText(p) {
  if (!p || !p.source) return "giá: chưa nạp";
  if (p.source === "unknown") return `model ${p.model}: chưa có giá trong cấu hình`;
  return `${p.model}: $${p.input_per_1m}/$${p.output_per_1m} mỗi 1M token (${p.source === "env" ? ".env" : "monitoring.toml"})`;
}

function Chip({ k, v, warn }) {
  return (
    <span className={`chip ${warn ? "warn" : ""}`}>
      <span className="muted">{k}</span> {v ?? DASH}
    </span>
  );
}

function Severity({ s, text }) {
  return (
    <span className={`sev ${s}`}>
      <span className="sev-icon" aria-hidden="true">{s === "critical" ? "▲" : "●"}</span>
      {text ?? (s === "critical" ? "nghiêm trọng" : "cảnh báo")}
    </span>
  );
}

function Alerts({ alerts }) {
  const active = alerts?.active || [];
  if (!active.length) {
    return (
      <div className="alerts calm">
        <span className="sev good"><span className="sev-icon" aria-hidden="true">✓</span>Không có cảnh báo đang bật</span>
      </div>
    );
  }
  return (
    <div className="alerts" role="status" aria-live="polite">
      {active.map((a) => (
        <div key={a.rule} className={`alert-row ${a.severity}`}>
          <Severity s={a.severity} />
          <span className="alert-msg">{a.message}</span>
          <span className="muted">{a.detail} · từ {a.ts?.slice(11, 19)} · <code>{a.rule}</code></span>
        </div>
      ))}
    </div>
  );
}

function Tile({ label, value, sub, base, series, unit, meter, meterLabel, small }) {
  return (
    <div className="tile">
      <div className="tile-label">{label}</div>
      <div className={`tile-value ${small ? "small" : ""}`}>{value}</div>
      {sub && <div className="tile-sub">{sub}</div>}
      {base && <div className="tile-base">{base}</div>}
      {series && <Sparkline values={series} unit={unit} label={label} />}
      {meter != null && (
        <div className="meter" role="meter" aria-valuemin={0} aria-valuemax={1} aria-valuenow={meter} aria-label={meterLabel}>
          <div className={`meter-fill ${meter > 1 ? "over" : meter > 0.8 ? "near" : ""}`} style={{ width: `${Math.min(100, meter * 100)}%` }} />
        </div>
      )}
    </div>
  );
}

const SW = 180;
const SH = 36;

function Sparkline({ values, unit, label }) {
  const [hover, setHover] = useState(null);
  const pts = useMemo(() => sparkPoints(values.slice(-120), SW, SH), [values]);
  if (pts.length < 2) return <div className="spark-empty muted">chưa đủ dữ liệu</div>;
  const d = pts.map((p, i) => `${i ? "L" : "M"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
  const last = pts[pts.length - 1];
  const show = hover ?? last;
  const fmtV = (v) => (unit === "%" ? pct(v, 0) : `${fmt(v)} ${unit}`);
  const onMove = (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * SW;
    let best = pts[0];
    for (const p of pts) if (Math.abs(p.x - x) < Math.abs(best.x - x)) best = p;
    setHover(best);
  };
  const ago = (p) => `${pts.length > 0 ? Math.round(values.slice(-120).length - 1 - p.i) : 0} s trước`;
  return (
    <div className="spark">
      <svg viewBox={`0 0 ${SW} ${SH}`} width="100%" height={SH} role="img"
           aria-label={`${label}: ${pts.length} điểm, mới nhất ${fmtV(last.v)}`}
           onMouseMove={onMove} onMouseLeave={() => setHover(null)}>
        <path d={d} className="spark-line" />
        {hover && <line x1={hover.x} x2={hover.x} y1={0} y2={SH} className="spark-cross" />}
        <circle cx={show.x} cy={show.y} r={4} className="spark-dot" />
      </svg>
      <div className="spark-tip muted">{hover ? `${fmtV(hover.v)} · ${ago(hover)}` : `2 phút gần nhất · mới nhất ${fmtV(last.v)}`}</div>
    </div>
  );
}
