import { useState } from "react";
import { useWebSocket } from "../hooks/useWebSocket";
import { Controls, Feed, Heading } from "./Controls";
import { api, errorMessage } from "../api";
import type { BrakeFrame } from "../types/fairness";

export function ReceiptCheck({ id, receipt }: { id: string; receipt: string }) {
  const [check, setCheck] = useState("");
  async function verify() {
    try {
      const r = await api<{ valid: boolean; receipt_sha256: string }>(
        "/api/engine2/dispute/" + id + "/verify",
      );
      setCheck(
        r.valid && r.receipt_sha256 === receipt
          ? "Verified · SHA-256 matches"
          : "Invalid · evidence mismatch",
      );
    } catch (e) {
      setCheck(errorMessage(e));
    }
  }
  return (
    <div className="sectionfoot">
      <button onClick={verify}>Verify SHA-256 receipt</button>
      <output>{check}</output>
    </div>
  );
}

export function Stage2Fairness() {
  const { data, connection } = useWebSocket<BrakeFrame>("/ws/engine2");
  const [error, setError] = useState(""),
    [pending, busy] = useState(false);
  const event = data?.event,
    v = event?.verdict,
    f = event?.telemetry;
  const base = "/api/engine2/dispute/" + event?.event_id;
  const points = data?.waveform ?? [],
    last = points.at(-1)?.t ?? 0,
    first = Math.max(0, last - 4);
  const visible = points.filter((p) => p.t >= first);
  const peakPoint = visible.reduce<(typeof visible)[number] | null>(
    (best, p) => (!best || p.g > best.g ? p : best),
    null,
  );
  const peak = peakPoint?.g ?? 0;
  const current = data?.decel_g_equiv ?? 0;
  const yMax =
    peak >= 0.35
      ? Math.ceil(Math.max(0.5, peak * 1.15) * 10) / 10
      : peak >= 0.08
        ? 0.45
        : Math.max(0.06, Math.ceil(peak * 1.45 * 50) / 50);
  const padL = 40,
    padR = 428,
    padT = 18,
    padB = 110,
    plotW = padR - padL,
    plotH = padB - padT;
  const x = (t: number) =>
    padL + Math.max(0, Math.min(1, (t - first) / 4)) * plotW;
  const y = (g: number) =>
    padB - (Math.max(0, Math.min(g, yMax)) / yMax) * plotH;
  const tracePts = visible.map((p) => `${x(p.t).toFixed(1)},${y(p.g).toFixed(1)}`);
  const areaPath =
    visible.length >= 2
      ? `M ${x(visible[0].t).toFixed(1)},${padB} L ${tracePts.join(" L ")} L ${x(visible[visible.length - 1].t).toFixed(1)},${padB} Z`
      : "";
  const strokeColor =
    current >= 0.4 ? "#ef4444" : current >= 0.02 ? "#22c55e" : "#f4f5f7";
  const lastSample = visible.at(-1) ?? null;
  async function trigger() {
    busy(true);
    try {
      await api("/api/engine2/trigger", {});
      setError("");
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      busy(false);
    }
  }
  async function jumpAndTrigger(ts: number) {
    busy(true);
    try {
      await api("/api/engine2/playback", {
        clip: data?.clip ?? undefined,
        playing: false,
        seek_sec: ts,
      });
      await api("/api/engine2/trigger", { timestamp: ts });
      setError("");
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      busy(false);
    }
  }
  return (
    <>
      <Heading
        title="Causal fairness"
        subtitle="Brake evidence, event review and dispute receipts"
        connection={connection}
      />
      <Controls engine="engine2" frame={data}>
        <button
          className="accent"
          disabled={pending || data?.processing || data?.timestamp == null}
          onClick={trigger}
        >
          {data?.processing ? "Reviewing evidence…" : "Trigger harsh brake"}
        </button>
        {data?.peak_brake_ts != null && (
          <button
            disabled={pending || data?.processing || data?.timestamp == null}
            onClick={() => jumpAndTrigger(data.peak_brake_ts!)}
          >
            Jump &amp; Trigger Peak Brake ({data.peak_brake_ts.toFixed(1)}s)
          </button>
        )}
      </Controls>
      {(error || data?.event_error || data?.error) && (
        <p role="alert">{error || data?.event_error || data?.error}</p>
      )}
      <section className="split equal">
        <article>
          <h2>
            Road evidence <small>{data?.status ?? "Offline"}</small>
          </h2>
          <Feed
            url="/api/engine2/feed"
            label="Fairness dashcam"
            waiting="Select a brake clip to fill the RAM buffer."
          />
          <h3>
            Visual braking waveform{" "}
            <small>
              {current.toFixed(3)} proxy · peak {peak.toFixed(3)}
            </small>
          </h3>
          <svg
            className="wave"
            viewBox="0 0 440 132"
            role="img"
            aria-label="Optical-flow braking waveform and 0.40 proxy threshold"
          >
            <defs>
              <linearGradient id="wave-fill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={strokeColor} stopOpacity="0.22" />
                <stop offset="100%" stopColor={strokeColor} stopOpacity="0.01" />
              </linearGradient>
            </defs>
            {[0, yMax / 2, yMax].map((tick, idx) => {
              const py = y(tick);
              return (
                <g key={idx}>
                  <line
                    x1={padL}
                    x2={padR}
                    y1={py}
                    y2={py}
                    stroke={idx === 0 ? "rgba(255,255,255,0.14)" : "rgba(255,255,255,0.06)"}
                  />
                  <text
                    x={padL - 6}
                    y={py + 3}
                    textAnchor="end"
                    fill="#6f7582"
                    fontSize="9"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    {tick.toFixed(2)}
                  </text>
                </g>
              );
            })}
            {[0, 1, 2, 3, 4].map((sec) => {
              const px = padL + (sec / 4) * plotW;
              return (
                <g key={sec}>
                  <line
                    x1={px}
                    x2={px}
                    y1={padT}
                    y2={padB}
                    stroke="rgba(255,255,255,0.045)"
                  />
                  <text
                    x={px}
                    y={124}
                    textAnchor={sec === 0 ? "start" : sec === 4 ? "end" : "middle"}
                    fill="#6f7582"
                    fontSize="9"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    {sec === 4 ? "now" : `-${4 - sec}s`}
                  </text>
                </g>
              );
            })}
            {yMax <= 0.15 && (
              <g>
                <line
                  x1={padL}
                  x2={padR}
                  y1={y(0.02)}
                  y2={y(0.02)}
                  stroke="rgba(34, 197, 94, 0.42)"
                  strokeDasharray="3 3"
                />
                <text
                  x={padR - 2}
                  y={y(0.02) - 4}
                  textAnchor="end"
                  fill="rgba(74, 222, 128, 0.8)"
                  fontSize="8.5"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  0.020 evidence floor
                </text>
              </g>
            )}
            <line
              x1={padL}
              x2={padR}
              y1={yMax >= 0.4 ? y(0.4) : padT}
              y2={yMax >= 0.4 ? y(0.4) : padT}
              stroke="rgba(239, 68, 68, 0.65)"
              strokeDasharray="5 4"
            />
            <text
              x={padL + 4}
              y={(yMax >= 0.4 ? y(0.4) : padT) - 4}
              fill="#fca5a5"
              fontSize="9"
              fontFamily="IBM Plex Mono, monospace"
            >
              {yMax >= 0.4 ? "0.40 auto-trigger" : "0.40 auto-trigger ↑ (auto-zoomed)"}
            </text>
            {areaPath && <path d={areaPath} fill="url(#wave-fill)" />}
            {tracePts.length >= 2 && (
              <polyline
                points={tracePts.join(" ")}
                fill="none"
                stroke={strokeColor}
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            )}
            {peakPoint && peak >= 0.005 && (
              <g>
                <circle
                  cx={x(peakPoint.t)}
                  cy={y(peakPoint.g)}
                  r="2.6"
                  fill="#0b0c0e"
                  stroke="#f59e0b"
                  strokeWidth="1.5"
                />
                <text
                  x={Math.min(padR - 36, Math.max(padL + 36, x(peakPoint.t)))}
                  y={Math.max(padT + 10, y(peakPoint.g) - 6)}
                  textAnchor="middle"
                  fill="#fcd34d"
                  fontSize="8.5"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  {peakPoint.g.toFixed(3)}
                </text>
              </g>
            )}
            {lastSample && (
              <g>
                <circle
                  cx={x(lastSample.t)}
                  cy={y(lastSample.g)}
                  r="5.5"
                  fill={strokeColor}
                  fillOpacity="0.18"
                />
                <circle
                  cx={x(lastSample.t)}
                  cy={y(lastSample.g)}
                  r="2.5"
                  fill={strokeColor}
                />
              </g>
            )}
          </svg>
          <small className="note">Gaze source · Prerecorded clip (presenter webcam excluded from fault scoring)</small>
        </article>
        <article>
          <h2>
            Three-panel visual proof{" "}
            <small>{event ? "Locked" : "Awaiting event"}</small>
          </h2>
          {event && v && f ? (
            <div className="evidence">
              <img
                src={base + "/sheet"}
                alt="Three dashcam frames submitted for review"
              />
              <div className="verdict-head">
                <h3
                  className={
                    v.verdict === "DEFENSIVE_EVASION" ? "green" : "orange"
                  }
                >
                  {v.verdict === "DEFENSIVE_EVASION"
                    ? (event.duplicate_of ? "Previously credited · Defensive evasion" : "Rewarded · Defensive evasion")
                    : v.verdict === "INSUFFICIENT_EVIDENCE" ? "Review · Insufficient evidence" : "Coached · Avoidable risk"}
                </h3>
                <small>
                  {v.inference_mode} · {v.latency_ms} ms · {(v.confidence * 100).toFixed(0)}%
                </small>
              </div>
              {event.duplicate_of && <p className="muted-line">Previously reviewed · {event.duplicate_of}</p>}
              <p>{v.evidence_summary}</p>
              <p className="muted-line">{v.coaching_note}</p>
              <dl className="spec-grid">
                {Object.entries({
                  Clip: f.clip,
                  Trigger:
                    f.trigger_provenance + " · " + f.trigger_ts_s.toFixed(2) + " s",
                  "Visual brake proxy": f.peak_decel_g.toFixed(3),
                  "Observed road gaze":
                    f.gaze_on_road_pct_last_2s == null
                      ? "Unavailable"
                      : f.gaze_on_road_pct_last_2s + "%",
                  "Lateral entry": f.new_lateral_track_entered_corridor
                    ? "Detected"
                    : "None observed",
                  "Lead TTC at −2 s":
                    f.lead_vehicle_ttc_t_minus_2s == null
                      ? "Unavailable"
                      : f.lead_vehicle_ttc_t_minus_2s.toFixed(2) + " s",
                  Cause: v.root_cause.replaceAll("_", " "),
                  "Fault estimate": v.driver_fault_score.toFixed(2) + " / 1",
                  "Skill adjustment":
                    (v.defensive_skill_delta >= 0 ? "+" : "") +
                    v.defensive_skill_delta +
                    " points",
                }).map(([k, n]) => (
                  <div key={k}>
                    <dt>{k}</dt>
                    <dd>{n}</dd>
                  </div>
                ))}
              </dl>
            </div>
          ) : (
            <p className="empty">
              A brake event captures the approach, the final second and the
              trigger frame.
            </p>
          )}
        </article>
      </section>
      {event && (
        <section className="split equal lower">
          <article>
            <h2>
              Locked dispute clip <small>3.0 s · {event.codec}</small>
            </h2>
            <video
              key={event.event_id}
              controls
              preload="auto"
              src={base + "/clip"}
              aria-label="Dispute clip"
            />
            <code className="digest">{event.receipt_sha256}</code>
            <ReceiptCheck
              key={event.event_id}
              id={event.event_id}
              receipt={event.receipt_sha256}
            />
          </article>
          <article>
            <h2>
              Anonymous friction token{" "}
              <small>
                {event.friction
                  ? event.friction.payload_bytes + " / 500 B"
                  : "No emission"}
              </small>
            </h2>
            {event.friction ? (
              <div className="evidence">
                <pre>{event.friction.raw_json}</pre>
                <div className="token-meta">
                  <span className="green">Zero PII · DPDP Aligned</span>
                  <small>Coarse H3 cell · 5-min bucket</small>
                </div>
              </div>
            ) : (
              <p className="empty">
                {event.duplicate_of
                  ? "This episode was already reviewed. No additional token or score change."
                  : event.verdict.verdict === "INSUFFICIENT_EVIDENCE"
                  ? "Abstained events emit no friction token and apply zero score change."
                  : "Coaching events only update the ledger."}
              </p>
            )}
          </article>
        </section>
      )}
    </>
  );
}
