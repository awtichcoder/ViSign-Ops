// GĐ6: so stable với canary cạnh nhau, ngưỡng rollback, cỡ mẫu tối thiểu, nút rollback, nhật ký rollback.
// Đọc /api/release mỗi 2 giây. Màu: trạng thái dùng bảng status (luôn kèm biểu tượng + chữ); stable/canary là CỘT
// của bảng nên không cần màu riêng.
import { useEffect, useState } from "react";

import { DASH, ms, num, pct } from "./format.js";
import { checkState, gateView, localTime, sampleProgress } from "./release.js";

const RULES = {
  first_pass: { label: "Pass schema lần đầu", fmt: (v) => pct(v), limitText: (l) => `≥ ${pct(l)}` },
  latency_frame_p95: { label: "Độ trễ frame p95", fmt: (v) => ms(v), limitText: (l) => `≤ ${ms(l)}` },
  latency_sentence_p95: { label: "Độ trễ ghép câu p95", fmt: (v) => ms(v), limitText: (l) => `≤ ${ms(l)}` },
  gloss_rate: { label: "Gloss mỗi 1.000 frame", fmt: (v) => (v == null ? DASH : num(v * 1000, 1)), limitText: (l) => `≥ ${num(l * 1000, 1)}` },
  error_rate: { label: "Tỷ lệ lỗi (fallback / câu cần LLM)", fmt: (v) => pct(v), limitText: (l) => `≤ ${pct(l)}` },
};

const EXTRA = [
  ["sessions", "Phiên (trong cửa sổ)", (v) => num(v)],
  ["sessions_active", "Phiên đang chạy", (v) => num(v)],
  ["sentences", "Câu", (v) => num(v)],
  ["llm_sentences", "Câu gọi LLM", (v) => num(v)],
  ["retries_per_llm_sentence", "Retry mỗi câu gọi LLM", (v) => num(v, 2)],
  ["frame_p50_ms", "Độ trễ frame p50", (v) => ms(v)],
  ["glosses_per_session", "Gloss mỗi phiên", (v) => num(v, 1)],
  ["gloss_confidence_mean", "Độ tin cậy gloss trung bình", (v) => num(v, 2)],
];

export default function Release() {
  const [st, setSt] = useState(null);
  const [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false);

  const load = () =>
    fetch("/api/release")
      .then((r) => r.json())
      .then((d) => {
        setSt(d);
        window.__visignRelease = d;
      })
      .catch(() => {});

  useEffect(() => {
    load();
    const t = setInterval(load, 2000);
    return () => clearInterval(t);
  }, []);

  if (!st) return null;
  const V = st.versions || {};
  const M = st.metrics || {};
  const cfg = st.rollback_config || {};
  const gate = gateView(st.gate);

  const act = async (action) => {
    const reason = window.prompt(action === "rollback" ? "Lý do rollback canary:" : "Lý do bật lại canary:", "");
    if (reason == null) return;
    setBusy(true);
    try {
      const r = await fetch(`/api/release/${action}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reason }),
      });
      const d = await r.json();
      setMsg(r.ok ? (action === "rollback" ? "Đã rollback: phiên mới vào stable." : "Đã bật lại canary.") : `Lỗi: ${d.error}`);
      load();
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="release" aria-label="Phát hành stable và canary">
      <h2>Phát hành: stable và canary</h2>
      <div className="labels">
        <span className="chip"><span className="muted">stable </span><code>{V.stable?.["visign.version"]}</code></span>
        {st.canary_configured ? (
          <span className="chip"><span className="muted">canary </span><code>{V.canary?.["visign.version"]}</code></span>
        ) : gate?.blocked ? (
          <span className="sev critical chip"><span className="sev-icon" aria-hidden="true">■</span>
            canary bị chặn ở cổng phát hành: mọi phiên vào stable</span>
        ) : (
          <span className="chip muted">chưa cấu hình canary (backend/resources/releases.toml)</span>
        )}
        {st.canary_configured && (
          st.canary_enabled ? (
            <span className="sev good chip"><span className="sev-icon" aria-hidden="true">●</span>
              canary đang chạy · {num(st.canary_percent)}% phiên mới · {num(st.seconds_since_canary_start)} s</span>
          ) : (
            <span className="sev critical chip"><span className="sev-icon" aria-hidden="true">■</span>
              canary đã tắt (rollback): mọi phiên mới vào stable</span>
          )
        )}
        <span className="chip"><span className="muted">phiên từ lúc khởi động </span>
          stable {num(st.sessions_total?.stable)} · canary {num(st.sessions_total?.canary)}</span>
        <span className="spacer" />
        {st.canary_configured && (st.canary_enabled ? (
          <button className="danger" disabled={busy} onClick={() => act("rollback")}>Rollback canary</button>
        ) : (
          <button disabled={busy} onClick={() => act("resume")}>Bật lại canary</button>
        ))}
      </div>
      {msg && <p className="small">{msg}</p>}
      {gate && (
        <p className="small">
          <span className="muted">Cổng kiểm tra trước phát hành: </span>{gate.text}
          {gate.when && <span className="muted"> · chấm lúc {localTime(gate.when)}</span>}
        </p>
      )}

      {st.canary_configured && (
        <>
          <table className="grid">
            <thead>
              <tr>
                <th>ngưỡng rollback (canary so với stable)</th>
                <th className="r">stable</th><th className="r">canary</th><th className="r">giới hạn canary</th>
                <th>cỡ mẫu mỗi bên (stable / canary / cần)</th><th>trạng thái</th>
              </tr>
            </thead>
            <tbody>
              {(st.checks || []).map((c) => {
                const R = RULES[c.rule] || { label: c.rule, fmt: (v) => num(v, 3), limitText: (l) => num(l, 3) };
                const s = checkState(c);
                const p = sampleProgress(c);
                return (
                  <tr key={c.rule} className={s === "violated" ? "row-bad" : ""}>
                    <td>{R.label}<div className="muted small">{c.text}</div></td>
                    <td className="r">{R.fmt(c.stable)}</td>
                    <td className="r"><strong>{R.fmt(c.canary)}</strong></td>
                    <td className="r muted">{c.limit == null ? DASH : R.limitText(c.limit)}</td>
                    <td>
                      <div className="small">{num(c.need?.stable)} / {num(c.need?.canary)} / {num(c.need?.per_side)}
                        <span className="muted"> · phiên {num(c.need?.sessions_stable)} / {num(c.need?.sessions_canary)} / {num(c.need?.sessions)}</span></div>
                      <div className="meter" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(p * 100)}
                           aria-label={`đủ mẫu ${Math.round(p * 100)}%`}>
                        <div className="meter-fill" style={{ width: `${p * 100}%` }} />
                      </div>
                    </td>
                    <td>
                      {s === "waiting" && <span className="sev"><span className="sev-icon" aria-hidden="true">…</span><span className="muted">chưa đủ mẫu</span></span>}
                      {s === "ok" && <span className="sev good"><span className="sev-icon" aria-hidden="true">✓</span>trong ngưỡng</span>}
                      {s === "noise" && <span className="sev warning"><span className="sev-icon" aria-hidden="true">≈</span>vượt, nhưng trong sai số đo</span>}
                      {s === "violated" && <span className="sev critical"><span className="sev-icon" aria-hidden="true">✗</span>vi phạm</span>}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>

          <table className="grid narrow">
            <thead><tr><th>chỉ số khác (cửa sổ {num(cfg.window_s)} s)</th><th className="r">stable</th><th className="r">canary</th></tr></thead>
            <tbody>
              {EXTRA.map(([k, label, f]) => (
                <tr key={k}><td>{label}</td><td className="r">{f(M.stable?.[k])}</td><td className="r">{f(M.canary?.[k])}</td></tr>
              ))}
            </tbody>
          </table>
        </>
      )}

      <h2>Nhật ký rollback</h2>
      {(st.rollbacks || []).length === 0 ? (
        <p className="muted">Chưa có lần rollback nào. Log JSON: <code>logs/rollbacks.jsonl</code>.
          Dòng lệnh: <code>python -m backend.release rollback --reason "…"</code></p>
      ) : (
        <table className="grid">
          <thead><tr><th>thời điểm</th><th>sự kiện</th><th>lý do</th><th className="r">sau khi bật canary</th><th className="r">phiên canary</th></tr></thead>
          <tbody>
            {[...st.rollbacks].reverse().map((r, i) => (
              <tr key={i}>
                <td className="muted">{localTime(r.ts)}</td>
                <td>{r.event === "rollback" ? (r.kind === "auto" ? "rollback tự động" : "rollback thủ công") : "bật lại canary"}</td>
                <td className="small">{r.reason}</td>
                <td className="r">{r.seconds_since_canary_start == null ? DASH : `${num(r.seconds_since_canary_start, 1)} s`}</td>
                <td className="r">{r.canary_sessions_total == null ? DASH : num(r.canary_sessions_total)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
