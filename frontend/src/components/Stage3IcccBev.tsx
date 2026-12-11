import { useEffect, useRef, useState } from "react";
import { api, errorMessage } from "../api";
import { useWebSocket } from "../hooks/useWebSocket";
import { Controls, Feed, Heading } from "./Controls";
import { BevRadar, colors, useSignalAdvisory } from "./BevRadar";
import type { Engine3Frame, JunctionResponse, Point } from "../types/sahaj";

export function Stage3IcccBev() {
  const [replay,setReplay] = useState<{event:{track_ids:number[],classes:string[],cell:number[],pet_sec:number,exit_a:number,timestamp:number,verified:boolean},frames:{image:string,timestamp:number}[]} | null>(null);
  const [replayError,setReplayError] = useState("");
  async function inspect(id:string) {
    try {setReplay(await api("/api/engine3/conflict/"+id));setReplayError("");}
    catch(e){setReplay(null);setReplayError(errorMessage(e));}
  }

  const { data, connection } = useWebSocket<Engine3Frame>("/ws/engine3");
  useEffect(() => {
    setReplay(null);
    setReplayError("");
  }, [data?.clip]);
  useEffect(() => {
    if ((data?.promoted_count ?? 0) === 0) {
      setReplay(null);
      setReplayError("");
    }
  }, [data?.promoted_count]);
  const [info, setInfo] = useState<JunctionResponse | null>(null),
    [error, setError] = useState(""),
    [editing, edit] = useState(false);
  const [points, setPoints] = useState<Point[]>([]),
    [busy, setBusy] = useState(false),
    [showLanes, setShowLanes] = useState(true),
    [showTrails, setShowTrails] = useState(true),
    [showIds, setShowIds] = useState(false);
  const advice = useSignalAdvisory(data);
  const drag = useRef<number | null>(null);
  const editingRef = useRef(editing);
  editingRef.current = editing;
  const refresh = async (forcePoints = false) => {
    const result = await api<JunctionResponse>("/api/engine3/config");
    setInfo(result);
    if (forcePoints || !editingRef.current) {
      setPoints(result.config.image_points);
    }
    setError("");
  };
  useEffect(() => {
    refresh().catch((e) => setError(errorMessage(e)));
  }, [connection]);
  async function apply() {
    if (!info) return;
    setBusy(true);
    try {
      await api("/api/engine3/homography", {
        junction: info.junction,
        image_points: points,
      });
      await refresh(true);
      edit(false);
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  }
  const config = info?.config,
    w = config?.image_size[0] ?? 1280,
    h = config?.image_size[1] ?? 720;
  return (
    <>
      <Heading
        title="Junction radar"
        subtitle="Tilted CCTV to metric bird’s-eye view"
        connection={connection}
      />
      <Controls engine="engine3" frame={data}>
        {info && info.junctions.length > 1 && (
          <label>
            Junction
            <select
              value={info.junction}
              onChange={async (e) => {
                try {
                  await api("/api/engine3/playback", {
                    junction: e.target.value,
                    playing: true,
                  });
                  await refresh();
                } catch (ex) {
                  setError(errorMessage(ex));
                }
              }}
            >
              {info.junctions.map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </label>
        )}
      </Controls>
      {(error || data?.error) && <p role="alert">{error || data?.error}</p>}
      <section className="split equal">
        <article>
          <h2>
            Junction CCTV <small>{data?.status ?? "Offline"}</small>
          </h2>
          <Feed
            url="/api/engine3/cctv_feed"
            label="Tilted junction CCTV"
            aspect={w / h}
            waiting="Select a junction clip to start projection."
          >
            {editing && (
              <svg
                className="anchors"
                viewBox={"0 0 " + w + " " + h}
                onPointerMove={(e) => {
                  if (drag.current === null) return;
                  const r = e.currentTarget.getBoundingClientRect(),
                    p: Point = [
                      Math.max(
                        0,
                        Math.min(w, ((e.clientX - r.left) * w) / r.width),
                      ),
                      Math.max(
                        0,
                        Math.min(h, ((e.clientY - r.top) * h) / r.height),
                      ),
                    ];
                  setPoints(points.map((v, i) => (i === drag.current ? p : v)));
                }}
                onPointerUp={() => (drag.current = null)}
                onPointerCancel={() => (drag.current = null)}
              >
                <polygon
                  points={points.map((v) => v.join(",")).join(" ")}
                  fill="rgba(244, 245, 247, 0.1)"
                  stroke="#f4f5f7"
                  strokeWidth="2.5"
                />
                {points.map(([x, y], i) => (
                  <g
                    key={i}
                    onPointerDown={(e) => {
                      drag.current = i;
                      e.currentTarget.ownerSVGElement!.setPointerCapture(
                        e.pointerId,
                      );
                    }}
                  >
                    <circle cx={x} cy={y} r={w * 0.019} fill="#f4f5f7" />
                    <text
                      x={x}
                      y={y}
                      dy=".35em"
                      textAnchor="middle"
                      fontSize={w * 0.021}
                    >
                      {i + 1}
                    </text>
                  </g>
                ))}
              </svg>
            )}
          </Feed>
          <div className="sectionfoot">
            <button
              disabled={!info || busy}
              aria-pressed={editing}
              onClick={() => {
                setPoints(config?.image_points ?? []);
                edit(!editing);
              }}
            >
              {editing ? "Cancel editing" : "Edit four anchors"}
            </button>
            {editing && (
              <button className="accent" disabled={busy} onClick={apply}>
                Apply homography
              </button>
            )}
          </div>
          {editing && (
            <div className="coordinates">
              {points.map((p, i) => (
                <label key={i}>
                  Anchor {i + 1}
                  {p.map((n, j) => (
                    <input
                      type="number"
                      aria-label={"Anchor " + (i + 1) + " " + (j ? "v" : "u")}
                      key={j}
                      value={Math.round(n)}
                      onChange={(e) =>
                        setPoints(
                          points.map((pt, k) =>
                            k !== i
                              ? pt
                              : j
                                ? [pt[0], +e.target.value]
                                : [+e.target.value, pt[1]],
                          ),
                        )
                      }
                    />
                  ))}
                </label>
              ))}
            </div>
          )}
        </article>
        <article>
          <h2>
            Metric BEV{" "}
            <small>
              {data?.tracks?.length ?? 0} tracks ·{" "}
              {(data?.lanes?.length ?? 0) > 3
                ? `top 3 of ${data?.lanes?.length} lanes`
                : `${data?.lanes?.length ?? 0} virtual lanes`}
            </small>
          </h2>
          {advice.length > 0 && (
            <div className="signal-strip" aria-label="Read-only signal timing advisory">
              {advice.map((dir) => (
                <div key={dir.key} className={`signal-cell signal-${dir.action.toLowerCase()}`}>
                  <span className="signal-dir">
                    <i>{dir.arrow}</i> {dir.label}
                  </span>
                  <strong className="signal-time">
                    {dir.action === "GO"
                      ? `GO · ${dir.seconds}s`
                      : dir.action === "HOLD"
                        ? `HOLD · ${dir.seconds}s`
                        : `WAIT · ${dir.seconds}s`}
                  </strong>
                  <small>{dir.reason}</small>
                </div>
              ))}
            </div>
          )}
          {config && (
            <BevRadar
              frame={data}
              config={config}
              advice={advice}
              showLanes={showLanes}
              showTrails={showTrails}
              showIds={showIds}
            />
          )}
          <div className="legend bev-foot">
            <div className="bev-classes">
              {Object.entries(colors).map(([key, color]) => (
                <span key={key} style={{ color }}>
                  ▪ {key.replace("_", " ")}
                </span>
              ))}
            </div>
            <div className="bev-toggles" role="group" aria-label="Map layers">
              <button
                type="button"
                className={showLanes ? "chip on" : "chip"}
                aria-pressed={showLanes}
                onClick={() => setShowLanes((v) => !v)}
              >
                Lanes
              </button>
              <button
                type="button"
                className={showTrails ? "chip on" : "chip"}
                aria-pressed={showTrails}
                onClick={() => setShowTrails((v) => !v)}
              >
                Trails
              </button>
              <button
                type="button"
                className={showIds ? "chip on" : "chip"}
                aria-pressed={showIds}
                onClick={() => setShowIds((v) => !v)}
              >
                IDs
              </button>
            </div>
          </div>
        </article>
      </section>
      <section className="split equal lower">
        <article>
          <h2>Phase pressure</h2>
          <div className="pressure-stack">
            {data?.phases?.map((p) => (
              <div className="phase-block" key={p.phase_id}>
                <h3>
                  {p.phase_id}
                  <small className={p.spillback_active ? "orange" : ""}>
                    {p.spillback_active ? "Spillback" : "Exit clear"}
                  </small>
                </h3>
                {(
                  [
                    ["Upstream", p.upstream_occ],
                    ["Downstream", p.downstream_occ],
                    ["Pressure", p.pressure],
                  ] as const
                ).map(([s, n]) => (
                  <div className="barrow" key={s}>
                    <span>{s}</span>
                    <meter aria-label={s} min="0" max="1" value={n} />
                    <b>{Math.round(n * 100)}%</b>
                  </div>
                ))}
                <p className="phase-advisory">{p.advisory}</p>
              </div>
            )) ?? (
              <p className="empty">
                Start a clip to measure approach and exit occupancy.
              </p>
            )}
          </div>
        </article>
        <article>
          <h2>
            Conflict evidence replay{" "}
            <small>
              {data?.promoted_count ?? 0} promoted · {data?.unverified_candidates ?? 0} unverified
            </small>
          </h2>
          {replayError && <p role="alert">{replayError}</p>}
          {replay && (
            <div className="replay-inline">
              <h3>
                <span>
                  Cell {replay.event.cell.join(", ")} · tracks {replay.event.track_ids.join(" / ")}
                </span>
                <button onClick={() => setReplay(null)}>Close</button>
              </h3>
              <p className="replay-summary">
                B entry {replay.event.timestamp.toFixed(3)} − A exit {replay.event.exit_a.toFixed(3)} ={" "}
                {replay.event.pet_sec.toFixed(3)} {replay.event.verified ? "s" : "playback s"}
              </p>
              <div className="replay-frames">
                {replay.frames.map((f, i) => (
                  <figure key={i}>
                    <img src={f.image} alt={i ? "B entry frame" : "A exit frame"} />
                    <figcaption>
                      {replay.event.classes[i]} #{replay.event.track_ids[i]} · {f.timestamp.toFixed(3)} s
                    </figcaption>
                  </figure>
                ))}
              </div>
            </div>
          )}
          {data?.pet_events?.length ? (
            <ul className="conflict-list">
              {data.pet_events.slice(-12).map((e) => (
                <li key={e.event_id}>
                  <button onClick={() => inspect(e.event_id)}>
                    {e.classes.join(" × ")} · {e.verified ? "verified PET < 1.5s" : "candidate"} ·{" "}
                    {e.pet_sec.toFixed(2)} {e.verified ? "s" : "playback s"}
                  </button>
                  <span>{e.delta_psi_deg.toFixed(0)}°</span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="empty">No qualifying crossings in the current window.</p>
          )}
        </article>
      </section>
    </>
  );
}
