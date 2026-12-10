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
  const scale = Math.max(1, ...points.map((p) => p.g)),
    y = (g: number) => 100 - (g / scale) * 88;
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
            <small>{(data?.decel_g_equiv ?? 0).toFixed(2)} visual brake proxy</small>
          </h3>
          <svg
            className="wave"
            viewBox="0 0 400 110"
            role="img"
            aria-label="Optical-flow braking waveform and 0.40 proxy threshold"
          >
            <line
              x1="0"
              x2="400"
              y1={y(0.4)}
              y2={y(0.4)}
              stroke="#ef4444"
              strokeDasharray="5 4"
            />
            <text x="6" y={y(0.4) - 5} fill="#fca5a5" fontSize="10" fontFamily="IBM Plex Mono, monospace">
              0.40 proxy
            </text>
            <polyline
              points={points
                .filter((p) => p.t >= first)
                .map((p) => (p.t - first) * 100 + "," + y(p.g))
                .join(" ")}
              fill="none"
              stroke="#f4f5f7"
              strokeWidth="1.75"
            />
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
              <h3
                className={
                  v.verdict === "DEFENSIVE_EVASION" ? "green" : "orange"
                }
              >
                {v.verdict === "DEFENSIVE_EVASION"
                  ? (event.duplicate_of ? "Previously credited · Defensive evasion" : "Rewarded · Defensive evasion")
                  : v.verdict === "INSUFFICIENT_EVIDENCE" ? "Review · Insufficient evidence" : "Coached · Avoidable risk"}
              </h3>
              <p>Legacy telematics (g-only) vs. SAHAJ Causal · A threshold-only policy flags braking without context. {v.verdict === "DEFENSIVE_EVASION" ? "Defensive action carries zero penalty." : v.verdict === "INSUFFICIENT_EVIDENCE" ? "Insufficient evidence carries zero penalty." : "Coaching requires observed evidence."}</p>
              {event.duplicate_of && <p>Previously reviewed · {event.duplicate_of}</p>}
              <p>{v.evidence_summary}</p>
              <p>{v.coaching_note}</p>
              <small>
                {v.inference_mode} · {v.latency_ms} ms · confidence{" "}
                {v.confidence.toFixed(2)}
              </small>
              <dl>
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
                <span className="green">Zero PII · DPDP Aligned</span>
                <p>
                  Demo field policy · coarse location and five-minute time
                  bucket.
                </p>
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
