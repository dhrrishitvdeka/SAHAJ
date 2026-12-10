import { useEffect, useRef, useState } from "react";
import { StereoAlert } from "../audio/stereoAlert";
import { useWebSocket } from "../hooks/useWebSocket";
import { api, errorMessage } from "../api";
import { Controls, Feed, Heading } from "./Controls";
import type { Engine1Frame, Gaze, Hazard } from "../types/sahaj";

function polar(deg: number, r: number) {
  const a = (deg * Math.PI) / 180;
  return [180 + r * Math.sin(a), 168 - r * Math.cos(a)];
}
function wedge(angle: number, half: number, r: number) {
  return (
    "M180 168 L" +
    polar(angle - half, r).join(" ") +
    " A" +
    r +
    " " +
    r +
    " 0 0 1 " +
    polar(angle + half, r).join(" ") +
    " Z"
  );
}
function Radar({ gaze, tracks }: { gaze?: Gaze; tracks: Hazard[] }) {
  const angle = gaze?.fused_gaze_deg;
  return (
    <svg
      viewBox="0 0 360 196"
      role="img"
      aria-label="Top-down gaze cone and hazard bearings"
    >
      {[-75, -50, -25, 0, 25, 50, 75].map((a) => (
        <line
          key={a}
          x1="180"
          y1="168"
          x2={polar(a, 130)[0]}
          y2={polar(a, 130)[1]}
          stroke="rgba(255,255,255,0.09)"
        />
      ))}
      {[40, 80, 122].map((r) => (
        <path
          key={r}
          d={
            "M" +
            polar(-80, r).join(" ") +
            " A" +
            r +
            " " +
            r +
            " 0 0 1 " +
            polar(80, r).join(" ")
          }
          fill="none"
          stroke="rgba(255,255,255,0.14)"
        />
      ))}
      {angle != null && (
        <path
          d={wedge(angle, gaze!.adaptive_cone_deg, 122)}
          fill="rgba(34, 197, 94, 0.16)"
          stroke="#22c55e"
          strokeWidth="1.25"
        />
      )}
      {tracks
        .filter((v) => v.ttc_sec != null && v.ttc_sec <= 2.8)
        .map((v) => (
          <path
            key={v.track_id}
            d={wedge(v.azimuth_deg, 3, 98)}
            fill={v.state === "HARD_FLOOR_OVERRIDE" ? "#ef4444" : "#f59e0b"}
          >
            <title>
              {v.cls} #{v.track_id} · {v.ttc_sec?.toFixed(2)} s
            </title>
          </path>
        ))}
      <circle cx="180" cy="168" r="4" fill="#f4f5f7" />
      {["Left", "Ahead", "Right"].map((s, i) => (
        <text
          key={s}
          x={[34, 180, 326][i]}
          y={[174, 22, 174][i]}
          textAnchor="middle"
          fill="#6f7582"
          fontSize="10"
          fontFamily="IBM Plex Mono, monospace"
        >
          {s}
        </text>
      ))}
    </svg>
  );
}

export function Stage1GazeGate({audio}: {audio: StereoAlert}) {
  const last = useRef(-1);
  const [status, setStatus] = useState(audio.status),
    [error, setError] = useState(""),
    [pan, setPan] = useState(0);
  const enabled = status !== "locked";
  useEffect(() => {
    const timer = window.setInterval(() => setStatus(audio.status), 150);
    return () => window.clearInterval(timer);
  }, [audio]);
  const { data, connection } = useWebSocket<Engine1Frame>(
    "/ws/engine1",
    (frame) => {
      for (const cmd of [...(frame.audio_cmd ?? [])].sort(
        (a, b) => Number(b.urgent) - Number(a.urgent),
      )) {
        if (cmd.event_id <= last.current) continue;
        if (enabled && audio.play(cmd)) setPan(cmd.pan);
      }
      last.current = Math.max(
        last.current,
        ...(frame.audio_cmd ?? []).map((c) => c.event_id),
      );
    },
  );
  useEffect(() => {
    if (connection !== "online") last.current = -1;
  }, [connection]);
  const action = async (cal: boolean) => {
    try {
      if (cal) await api("/api/engine1/calibrate", {});
      else {
        await audio.enable();
        setStatus(audio.status);
      }
      setError("");
    } catch (e) {
      setError(errorMessage(e));
    }
  };
  const tracks = data?.tracks ?? [],
    gaze = data?.gaze;
  return (
    <>
      <Heading
        title="Driver attention"
        subtitle="Road hazards, cabin gaze and directional alerts"
        connection={connection}
      />
      <Controls engine="engine1" frame={data}>
        <button onClick={() => action(true)}>
          {gaze?.calibrating ? "Calibrating…" : "Zero-center calibrate (1s)"}
        </button>
        <button
          className="accent"
          disabled={enabled}
          onClick={() => action(false)}
        >
          {enabled ? "Stereo audio enabled" : "Enable stereo audio"}
        </button>
      </Controls>
      {(error || data?.error) && <p role="alert">{error || data?.error}</p>}
      <section className="split">
        <article>
          <h2>
            Dashcam <small>{data?.status ?? "Offline"}</small>
          </h2>
          <Feed
            url="/api/engine1/road_feed"
            label="Annotated dashcam"
            waiting="Select a road clip to start tracking."
          />
          <h3>
            Tracked road users <small>{tracks.length}</small>
          </h3>
          <div className="scroll tracks-scroll">
            <table>
              <thead>
                <tr>
                  {["Track", "Bearing", "TTC", "Attention"].map((v) => (
                    <th key={v}>{v}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {tracks.map((v) => (
                  <tr key={v.track_id}>
                    <td>
                      {v.cls} #{v.track_id}
                    </td>
                    <td>{v.azimuth_deg.toFixed(0)}°</td>
                    <td>{v.ttc_sec?.toFixed(2) ?? "—"}</td>
                    <td className={v.state}>
                      {v.state === "TTC_UNAVAILABLE"
                        ? "—"
                        : v.state.replaceAll("_", " ").toLowerCase()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {!tracks.length && <p className="empty">No tracked road users.</p>}
        </article>
        <article>
          <h2>
            Cabin{" "}
            <small>
              {gaze?.fallback_mode === "NONE"
                ? "Active"
                : gaze?.fallback_mode === "HEAD_YAW_ONLY"
                  ? "Head yaw"
                  : gaze?.fallback_mode === "NO_FACE_FAILSAFE"
                    ? "No face"
                    : "Waiting"}
            </small>
          </h2>
          <Feed
            url="/api/engine1/cabin_feed"
            label="Live mirrored cabin camera"
            waiting="Waiting for webcam 0…"
          />
          <h3>
            Attention radar{" "}
            <small>
              PERCLOS{" "}
              {gaze && gaze.fallback_mode !== "NO_FACE_FAILSAFE"
                ? Math.round(gaze.perclos_30s * 100) + "%"
                : "—"}
            </small>
          </h3>
          <Radar gaze={gaze} tracks={tracks} />
          <div className="legend">
            <span className="green">● Gaze cone</span>
            <span className="orange">▲ Hazard</span>
          </div>
        </article>
      </section>
      <section className="metrics">
        <h3>Legacy ADAS vs. SAHAJ</h3>
        <div className="metrics-grid">
          <div className="kpi-group">
            <span className="metric-kicker">Alert suppression</span>
            <div className="kpi-row">
              <div><em>Always-alert</em><strong>{data?.baseline_cues ?? 0}</strong></div>
              <div><em>SAHAJ cues</em><strong>{data?.sahaj_cues ?? 0}</strong></div>
              <div><em>Avoided</em><strong className="green">{data?.cues_avoided ?? 0}</strong></div>
            </div>
          </div>
          <div className="kpi-group">
            <span className="metric-kicker">Episode breakdown</span>
            <div className="kpi-row">
              <div><em>Zero-cue</em><strong>{data?.zero_cue_episodes ?? 0}/{data?.closed_episodes ?? 0}</strong></div>
              <div><em>Attended</em><strong>{data?.ever_attended_episodes ?? 0}</strong></div>
              <div><em>Hard-floor</em><strong className={data?.urgent_escalations ? "HARD_FLOOR_OVERRIDE" : ""}>{data?.urgent_escalations ?? 0}</strong></div>
            </div>
          </div>
          <div>
            <span>Last stereo pan</span>
            <div className="pan">
              L{" "}
              <b>
                <i style={{ left: (pan + 1) * 50 + "%" }} />
              </b>{" "}
              R
            </div>
          </div>
        </div>
      </section>
    </>
  );
}
