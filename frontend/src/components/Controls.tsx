import { useEffect, useRef, useState } from "react";
import { api, errorMessage } from "../api";
import type { PlaybackRequest, StreamStatus } from "../types/sahaj";

const DEFAULT_CLIPS: Record<string, string> = {
  engine1: "clip1_gaze_hazards.mp4",
  engine2: "clip2_defensive_brake.mp4",
  engine3: "clip4_junction_a.mp4",
};

const STAGE_EXCLUDED_CLIPS: Record<string, Set<string>> = {
  engine1: new Set([
    "clip2_defensive_brake.mp4",
    "clip3_avoidable_risk.mp4",
    "clip4_junction_a.mp4",
  ]),
  engine2: new Set(["clip1_gaze_hazards.mp4", "clip4_junction_a.mp4"]),
  engine3: new Set([
    "clip1_gaze_hazards.mp4",
    "clip2_defensive_brake.mp4",
    "clip3_avoidable_risk.mp4",
  ]),
};

function fmtTime(sec: number | undefined) {
  const s = Math.max(0, Math.floor(sec ?? 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${r.toString().padStart(2, "0")}`;
}

export function Controls({
  engine,
  frame,
  children,
}: {
  engine: string;
  frame: StreamStatus | null;
  children?: React.ReactNode;
}) {
  const [clips, setClips] = useState<string[]>([]),
    [error, setError] = useState(""),
    [pending, busy] = useState(false),
    autoSelected = useRef(false);
  useEffect(() => {
    let active = true;
    const refresh = () =>
      api<{ clips: string[] }>("/api/clips")
        .then((r) => {
          if (active) setClips(r.clips);
        })
        .catch((e) => {
          if (active) setError(errorMessage(e));
        });
    refresh();
    const id = setInterval(refresh, 5000);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, []);
  useEffect(() => {
    const defClip = DEFAULT_CLIPS[engine];
    if (
      autoSelected.current ||
      !defClip ||
      !clips.includes(defClip) ||
      frame?.clip ||
      frame?.status !== "idle"
    ) {
      return;
    }
    autoSelected.current = true;
    api("/api/" + engine + "/playback", { clip: defClip, playing: true }).catch(
      (e) => setError(errorMessage(e)),
    );
  }, [engine, clips, frame?.clip, frame?.status]);
  const change = async (body: PlaybackRequest) => {
    busy(true);
    try {
      await api("/api/" + engine + "/playback", body);
      setError("");
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      busy(false);
    }
  };
  return (
    <>
      <div className="controls">
        <div className="controls-left">
          <button
            className="play-btn"
            disabled={pending || !frame?.clip}
            onClick={() =>
              change({ clip: frame?.clip ?? undefined, playing: !frame?.playing })
            }
          >
            {frame?.playing ? (
              <>
                <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
                  <rect x="1.5" y="1" width="2.5" height="8" fill="currentColor" />
                  <rect x="6" y="1" width="2.5" height="8" fill="currentColor" />
                </svg>
                Pause
              </>
            ) : (
              <>
                <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
                  <path d="M2 1.2 8.8 5 2 8.8Z" fill="currentColor" />
                </svg>
                Play
              </>
            )}
          </button>
          <label className="clip-picker">
            <span className="sr-only">Video clip</span>
            <select
              value={frame?.clip ?? ""}
              disabled={pending}
              onChange={(e) => change({ clip: e.target.value, playing: true })}
            >
              <option value="" disabled>
                {clips.length ? "Select a clip" : "No clips available"}
              </option>
              {clips
                .filter(
                  (c) =>
                    !STAGE_EXCLUDED_CLIPS[engine]?.has(c) || c === frame?.clip,
                )
                .map((c) => (
                <option key={c} value={c}>
                  {engine === "engine2" && c === "clip2_defensive_brake.mp4"
                    ? "Defensive evasion"
                    : engine === "engine2" && c === "clip3_avoidable_risk.mp4"
                      ? "Open highway brake (abstention)"
                      : c}
                </option>
              ))}
            </select>
          </label>
        </div>
        {Boolean(frame?.duration_sec) && (
          <div className="controls-scrub">
            <span className="timecode">{fmtTime(frame?.position_sec)}</span>
            <input
              aria-label="Seek to second"
              type="range"
              min="0"
              max={frame!.duration_sec}
              step=".1"
              value={frame?.position_sec ?? 0}
              onChange={(e) => change({ seek_sec: Number(e.target.value) })}
            />
            <span className="timecode">{fmtTime(frame?.duration_sec)}</span>
          </div>
        )}
        {children && <div className="controls-right">{children}</div>}
      </div>
      {error && <p role="alert">{error}</p>}
    </>
  );
}

export function Heading({
  title,
  subtitle,
  connection,
  actions,
}: {
  title: string;
  subtitle: string;
  connection: string;
  actions?: React.ReactNode;
}) {
  return (
    <div className="heading">
      <div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
      </div>
      <div className="heading-actions">
        {actions}
        <span className={"connection " + connection}>
          {connection === "online"
            ? "Bus connected"
            : connection === "connecting"
              ? "Connecting"
              : "Bus offline"}
        </span>
      </div>
    </div>
  );
}

export function Feed({
  url,
  label,
  waiting,
  children,
  aspect,
}: {
  url: string;
  label: string;
  waiting: string;
  children?: React.ReactNode;
  aspect?: number;
}) {
  return (
    <div className="feed" style={{ aspectRatio: aspect || 16 / 9 }}>
      <div className="feedEmpty">
        <span className="cross">⌖</span>
        {waiting}
      </div>
      <img
        style={{ objectFit: aspect ? "fill" : "contain" }}
        src={url}
        alt={label}
      />
      {children}
    </div>
  );
}
