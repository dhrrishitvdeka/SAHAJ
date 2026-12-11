import { useEffect, useMemo, useRef, useState } from "react";
import type { Engine3Frame, Junction, Phase, Point, RoadClass } from "../types/sahaj";

export interface DirectionAdvice {
  key: string;
  label: string;
  arrow: string;
  action: "GO" | "WAIT" | "HOLD";
  seconds: number;
  reason: string;
}

interface PhaseMeta {
  key: string;
  label: string;
  arrow: string;
}

function phaseMeta(p: Phase, idx: number): PhaseMeta {
  const id = p.phase_id.toLowerCase();
  if (id.includes("north")) return { key: "north", label: "North → South", arrow: "↓" };
  if (id.includes("west")) return { key: "west", label: "West → East", arrow: "→" };
  if (id.includes("east")) return { key: "east", label: "East → West", arrow: "←" };
  if (id.includes("south")) return { key: "south", label: "South → North", arrow: "↑" };
  return { key: p.phase_id, label: p.phase_id, arrow: idx ? "→" : "↓" };
}

function round5(s: number) {
  return Math.max(15, Math.min(40, Math.round(s / 5) * 5));
}

/**
 * Hysteretic, minimum-hold read-only Max-Pressure timing controller.
 * Latches each phase for its full split and counts down smoothly on clip time
 * so single-frame occupancy jitter never causes flickering GO/WAIT flips.
 */
export function useSignalAdvisory(frame: Engine3Frame | null): DirectionAdvice[] {
  const ctrl = useRef<{
    clip: string | null | undefined;
    lastTs: number;
    activeIdx: 0 | 1;
    startedAt: number;
    duration: number;
    emaPressure: [number, number];
    emaDown: [number, number];
    spillSince: [number | null, number | null];
    spillLatched: [boolean, boolean];
    lastAdvice: DirectionAdvice[];
  }>({
    clip: null,
    lastTs: -1,
    activeIdx: 0,
    startedAt: 0,
    duration: 25,
    emaPressure: [0, 0],
    emaDown: [0, 0],
    spillSince: [null, null],
    spillLatched: [false, false],
    lastAdvice: [],
  });

  const clip = frame?.clip;
  const ts = frame?.timestamp ?? -1;
  const phases = frame?.phases;

  return useMemo(() => {
    if (!phases || phases.length < 2) return [];
    const a = phases[0],
      b = phases[1];
    const st = ctrl.current;
    const nowTs = Math.max(0, ts);

    // Same clip & exact timestamp (e.g., React StrictMode re-render or UI state toggle): reuse cached output
    if (clip === st.clip && nowTs === st.lastTs && st.lastAdvice.length === 2) {
      return st.lastAdvice;
    }

    // Reset controller on clip change, any backward seek/loop, or forward jump > 1.5s
    if (
      clip !== st.clip ||
      st.lastTs < 0 ||
      nowTs < st.lastTs ||
      nowTs - st.lastTs > 1.5
    ) {
      st.clip = clip;
      st.lastTs = nowTs;
      st.emaPressure = [a.pressure, b.pressure];
      st.emaDown = [a.downstream_occ, b.downstream_occ];
      st.spillSince = [
        a.spillback_active ? nowTs : null,
        b.spillback_active ? nowTs : null,
      ];
      st.spillLatched = [a.spillback_active, b.spillback_active];
      st.activeIdx = a.spillback_active && !b.spillback_active ? 1 : 0;
      st.startedAt = nowTs;
      st.duration = 25;
    } else if (nowTs > st.lastTs) {
      st.lastTs = nowTs;
      const alpha = 0.15;
      st.emaPressure[0] = alpha * a.pressure + (1 - alpha) * st.emaPressure[0];
      st.emaPressure[1] = alpha * b.pressure + (1 - alpha) * st.emaPressure[1];
      st.emaDown[0] = alpha * a.downstream_occ + (1 - alpha) * st.emaDown[0];
      st.emaDown[1] = alpha * b.downstream_occ + (1 - alpha) * st.emaDown[1];

      // True Schmitt-trigger spillback: requires continuous >=0.75 for 1.2s to latch, <0.58 to clear
      for (const i of [0, 1] as const) {
        const p = i === 0 ? a : b;
        if (p.spillback_active || st.emaDown[i] >= 0.75) {
          if (st.spillSince[i] === null) st.spillSince[i] = nowTs;
          if (nowTs - st.spillSince[i]! >= 1.2) st.spillLatched[i] = true;
        } else {
          st.spillSince[i] = null;
          if (st.emaDown[i] < 0.58) {
            st.spillLatched[i] = false;
          }
        }
      }

      const elapsed = nowTs - st.startedAt;
      const other: 0 | 1 = st.activeIdx === 0 ? 1 : 0;
      const activeSpilled = st.spillLatched[st.activeIdx] && !st.spillLatched[other];

      if (activeSpilled && elapsed >= 4.0) {
        // Active exit entered sustained spillback -> safely hand over to the clear direction
        st.activeIdx = other;
        st.startedAt = nowTs;
        st.duration = 30;
      } else if (elapsed >= st.duration) {
        if (st.spillLatched[other] && !st.spillLatched[st.activeIdx]) {
          // Never switch INTO a congested exit -> extend current clear phase
          st.startedAt = nowTs;
          st.duration = 15;
        } else {
          st.activeIdx = other;
          st.startedAt = nowTs;
          const wAct = 0.2 + st.emaPressure[other];
          const wWait = 0.2 + st.emaPressure[st.activeIdx === 0 ? 1 : 0];
          st.duration = round5(50 * (wAct / (wAct + wWait)));
        }
      }
    }

    const m0 = phaseMeta(a, 0);
    const m1 = phaseMeta(b, 1);
    const rem = Math.max(1, Math.ceil(st.duration - Math.max(0, nowTs - st.startedAt)));

    const rawSpill: [boolean, boolean] = [a.spillback_active, b.spillback_active];
    const holdReason = (idx: 0 | 1) =>
      rawSpill[idx] ? "Exit congested" : "Exit clearing · hold latch";
    const next: DirectionAdvice[] =
      st.spillLatched[0] && st.spillLatched[1]
        ? [
            { ...m0, action: "HOLD", seconds: rem, reason: holdReason(0) },
            { ...m1, action: "HOLD", seconds: rem, reason: holdReason(1) },
          ]
        : ([0, 1] as const).map((idx) => {
            const m = idx === 0 ? m0 : m1;
            if (idx === st.activeIdx) {
              return {
                ...m,
                action: "GO",
                seconds: rem,
                reason: rawSpill[idx] ? "Exit filling · verifying" : "Clear to move",
              };
            }
            if (st.spillLatched[idx]) {
              return { ...m, action: "HOLD", seconds: rem, reason: holdReason(idx) };
            }
            return { ...m, action: "WAIT", seconds: rem, reason: "Next phase" };
          });

    st.lastAdvice = next;
    return next;
  }, [clip, ts, phases]);
}

function laneLength(points: Point[]) {
  let sum = 0;
  for (let i = 1; i < points.length; i++) {
    sum += Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]);
  }
  return sum;
}

export const colors: Record<RoadClass, string> = {
  person: "#fbbf24",
  bicycle: "#c084fc",
  motorcycle: "#818cf8",
  auto_rickshaw: "#22c55e",
  car: "#60a5fa",
  truck: "#fb923c",
  bus: "#facc15",
};

function hexAlpha(hex: string, alpha: number) {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

export function BevRadar({
  frame,
  config,
  advice = [],
  showLanes = true,
  showTrails = true,
  showIds = false,
}: {
  frame: Engine3Frame | null;
  config: Junction;
  advice?: DirectionAdvice[];
  showLanes?: boolean;
  showTrails?: boolean;
  showIds?: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const hits = useRef<{ x: number; y: number; text: string }[]>([]);
  const trails = useRef<Map<number, Point[]>>(new Map());
  const lastClip = useRef<string | null | undefined>(null);
  const lastTs = useRef<number>(-1);
  const [tip, setTip] = useState("");

  useEffect(() => {
    const ts = frame?.timestamp ?? -1;
    if (frame?.clip !== lastClip.current || (ts >= 0 && ts < lastTs.current)) {
      trails.current.clear();
    }
    lastClip.current = frame?.clip;
    lastTs.current = ts;

    const active = new Set<number>();
    for (const v of frame?.tracks ?? []) {
      active.add(v.track_id);
      const list = trails.current.get(v.track_id) ?? [];
      const prev = list[list.length - 1];
      if (!prev || Math.hypot(v.x_m - prev[0], v.y_m - prev[1]) >= 0.15) {
        list.push([v.x_m, v.y_m]);
        if (list.length > 18) list.shift();
        trails.current.set(v.track_id, list);
      }
    }
    for (const id of trails.current.keys()) {
      if (!active.has(id)) trails.current.delete(id);
    }
  }, [frame]);

  const renderRef = useRef({
    frame,
    config,
    advice,
    showLanes,
    showTrails,
    showIds,
  });
  const scheduleRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    const canvas = ref.current!,
      ctx = canvas.getContext("2d")!;
    const reducedMotion = window.matchMedia(
      "(prefers-reduced-motion: reduce)",
    ).matches;
    let size = canvas.getBoundingClientRect();
    let id = 0;

    function draw(now: number) {
      const {
        frame: curFrame,
        config: curConfig,
        advice: curAdvice,
        showLanes: lanesOn,
        showTrails: trailsOn,
        showIds: idsOn,
      } = renderRef.current;
      const w = size.width,
        h = size.height;
      if (w <= 0 || h <= 0) return;

      const bounds = [
        ...curConfig.ground_points,
        ...Object.values(curConfig.approaches).flat(),
        ...Object.values(curConfig.exits).flat(),
      ];
      const xs = bounds.map((p) => p[0]),
        ys = bounds.map((p) => p[1]);
      const minX = Math.min(...xs) - 3,
        maxX = Math.max(...xs) + 4,
        minY = Math.min(...ys) - 5,
        maxY = Math.max(...ys) + 3;

      const dpi = window.devicePixelRatio || 1;
      if (
        canvas.width !== Math.round(w * dpi) ||
        canvas.height !== Math.round(h * dpi)
      ) {
        canvas.width = Math.round(w * dpi);
        canvas.height = Math.round(h * dpi);
      }
      ctx.setTransform(dpi, 0, 0, dpi, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const k = Math.min(w / (maxX - minX), h / (maxY - minY));
      const pos = ([x, y]: Point): Point => [
        w / 2 + (x - (maxX + minX) / 2) * k,
        h / 2 - (y - (minY + maxY) / 2) * k,
      ];

      function tracePoly(points: Point[]) {
        ctx.beginPath();
        points.forEach((p, i) => {
          const [x, y] = pos(p);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
      }

      function traceSmooth(points: Point[]) {
        if (points.length < 2) return;
        const pts = points.map(pos);
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        if (pts.length === 2) {
          ctx.lineTo(pts[1][0], pts[1][1]);
          return;
        }
        for (let i = 1; i < pts.length - 1; i++) {
          const mx = (pts[i][0] + pts[i + 1][0]) / 2;
          const my = (pts[i][1] + pts[i + 1][1]) / 2;
          ctx.quadraticCurveTo(pts[i][0], pts[i][1], mx, my);
        }
        const end = pts[pts.length - 1];
        ctx.lineTo(end[0], end[1]);
      }

      // 1. Subtle architectural metric grid
      ctx.strokeStyle = "rgba(255, 255, 255, 0.045)";
      ctx.lineWidth = 1;
      const step =
        5 * Math.max(1, Math.ceil(Math.max(maxX - minX, maxY - minY) / 250));
      for (let x = Math.ceil(minX / step) * step; x < maxX; x += step) {
        tracePoly([
          [x, minY],
          [x, maxY],
        ]);
        ctx.stroke();
      }
      for (let y = Math.ceil(minY / step) * step; y < maxY; y += step) {
        tracePoly([
          [minX, y],
          [maxX, y],
        ]);
        ctx.stroke();
      }

      // 2. Calibrated junction road surface (ground_points box)
      if (curConfig.ground_points.length === 4) {
        tracePoly(curConfig.ground_points);
        ctx.closePath();
        ctx.fillStyle = "rgba(255, 255, 255, 0.025)";
        ctx.fill();
        ctx.strokeStyle = "rgba(255, 255, 255, 0.12)";
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        ctx.stroke();
        ctx.setLineDash([]);
        // Corner registration crosshairs
        ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
        for (const gp of curConfig.ground_points) {
          const [cx, cy] = pos(gp);
          ctx.beginPath();
          ctx.moveTo(cx - 4, cy);
          ctx.lineTo(cx + 4, cy);
          ctx.moveTo(cx, cy - 4);
          ctx.lineTo(cx, cy + 4);
          ctx.stroke();
        }
      }

      // 3. Approach (IN) & Exit (OUT) zones tinted by latched signal timing advisory
      const adviceByKey = new Map(curAdvice.map((item) => [item.key, item]));
      for (const [zones, kind, stroke, fill, textCol] of [
        [
          curConfig.approaches,
          "IN",
          "rgba(96, 165, 250, 0.28)",
          "rgba(96, 165, 250, 0.04)",
          "rgba(147, 197, 253, 0.65)",
        ],
        [
          curConfig.exits,
          "OUT",
          "rgba(167, 139, 250, 0.22)",
          "rgba(167, 139, 250, 0.03)",
          "rgba(196, 181, 253, 0.55)",
        ],
      ] as const) {
        Object.entries(zones).forEach(([name, poly]) => {
          const adv = kind === "IN" ? adviceByKey.get(name.toLowerCase()) : undefined;
          const zStroke = adv
            ? adv.action === "GO"
              ? "rgba(34, 197, 94, 0.45)"
              : adv.action === "HOLD"
                ? "rgba(239, 68, 68, 0.45)"
                : "rgba(245, 158, 11, 0.42)"
            : stroke;
          const zFill = adv
            ? adv.action === "GO"
              ? "rgba(34, 197, 94, 0.06)"
              : adv.action === "HOLD"
                ? "rgba(239, 68, 68, 0.065)"
                : "rgba(245, 158, 11, 0.055)"
            : fill;
          const zText = adv
            ? adv.action === "GO"
              ? "rgba(74, 222, 128, 0.9)"
              : adv.action === "HOLD"
                ? "rgba(252, 165, 165, 0.9)"
                : "rgba(252, 211, 77, 0.9)"
            : textCol;
          tracePoly(poly);
          ctx.closePath();
          ctx.fillStyle = zFill;
          ctx.fill();
          ctx.strokeStyle = zStroke;
          ctx.lineWidth = 1;
          ctx.stroke();
          const screenPts = poly.map(pos);
          const minPx = Math.min(...screenPts.map((p) => p[0]));
          const minPy = Math.min(...screenPts.map((p) => p[1]));
          ctx.fillStyle = zText;
          ctx.font = "500 9.5px IBM Plex Mono, monospace";
          ctx.textAlign = "left";
          const label = adv
            ? `${name.toUpperCase()} · ${adv.action} ${adv.seconds}s`
            : `${name.toUpperCase()} · ${kind}`;
          ctx.fillText(label, minPx + 6, minPy + 12);
        });
      }

      // 4. Top 3 cleanest directional virtual lanes (decluttered)
      if (lanesOn) {
        const topLanes = [...(curFrame?.lanes ?? [])]
          .filter((l) => l.points.length >= 2)
          .sort((a, b) => laneLength(b.points) - laneLength(a.points))
          .slice(0, 3);
        for (const lane of topLanes) {
          traceSmooth(lane.points);
          ctx.strokeStyle = "rgba(34, 197, 94, 0.045)";
          ctx.lineWidth = Math.min(24, Math.max(8, 1.15 * lane.half_width_m * k));
          ctx.lineCap = "round";
          ctx.lineJoin = "round";
          ctx.stroke();

          traceSmooth(lane.points);
          ctx.strokeStyle = "rgba(34, 197, 94, 0.62)";
          ctx.lineWidth = 1.25;
          ctx.setLineDash([5, 5]);
          ctx.stroke();
          ctx.setLineDash([]);

          const midIdx = Math.floor(lane.points.length / 2);
          for (const ci of [midIdx, lane.points.length - 1]) {
            const prev = pos(lane.points[Math.max(0, ci - 1)]);
            const curr = pos(lane.points[ci]);
            const ang = Math.atan2(curr[1] - prev[1], curr[0] - prev[0]);
            ctx.save();
            ctx.translate(curr[0], curr[1]);
            ctx.rotate(ang);
            ctx.beginPath();
            ctx.moveTo(-5, -3.5);
            ctx.lineTo(1, 0);
            ctx.lineTo(-5, 3.5);
            ctx.strokeStyle = "#22c55e";
            ctx.lineWidth = 1.4;
            ctx.stroke();
            ctx.restore();
          }
        }
      }

      // 5. Fading motion trails behind active tracks
      if (trailsOn) {
        for (const v of curFrame?.tracks ?? []) {
          const pts = trails.current.get(v.track_id);
          if (!pts || pts.length < 2) continue;
          const col = colors[v.cls];
          for (let i = 1; i < pts.length; i++) {
            const a = pos(pts[i - 1]);
            const b = pos(pts[i]);
            const alpha = (i / pts.length) * 0.38;
            ctx.strokeStyle = hexAlpha(col, alpha);
            ctx.lineWidth = 1.35;
            ctx.beginPath();
            ctx.moveTo(a[0], a[1]);
            ctx.lineTo(b[0], b[1]);
            ctx.stroke();
          }
        }
      }

      // 6. Oriented vehicle silhouettes (largest first so bikes/pedestrians stay visible on top)
      hits.current = [];
      const visScale = curConfig.scale_verified ? 1 : 0.42;
      const ordered = [...(curFrame?.tracks ?? [])].sort(
        (a, b) =>
          b.footprint_l_m * b.footprint_w_m - a.footprint_l_m * a.footprint_w_m,
      );
      for (const v of ordered) {
        const [x, y] = pos([v.x_m, v.y_m]);
        const col = colors[v.cls];
        ctx.save();
        ctx.translate(x, y);
        ctx.rotate((-v.heading_deg * Math.PI) / 180);
        if (v.cls === "person") {
          const r = Math.max(3.8, (v.footprint_l_m * k * 0.8) / 2);
          ctx.beginPath();
          ctx.arc(0, 0, r, 0, Math.PI * 2);
          ctx.fillStyle = hexAlpha(col, 0.36);
          ctx.fill();
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.4;
          ctx.stroke();
        } else {
          const len = Math.max(10, v.footprint_l_m * visScale * k);
          const wid = Math.max(6, v.footprint_w_m * visScale * k);
          const rx = -len / 2;
          const ry = -wid / 2;
          const rad = Math.min(3.5, wid * 0.28);
          ctx.beginPath();
          ctx.roundRect(rx, ry, len, wid, rad);
          ctx.fillStyle = hexAlpha(col, 0.2);
          ctx.fill();
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.45;
          ctx.stroke();
          if (v.speed_mps >= 0.4) {
            if (len >= 16) {
              ctx.fillStyle = hexAlpha(col, 0.42);
              ctx.fillRect(
                len * 0.12,
                -wid * 0.34,
                Math.max(2.5, len * 0.15),
                wid * 0.68,
              );
            }
            ctx.fillStyle = "#ffffff";
            ctx.fillRect(len / 2 - 2, -wid * 0.28, 2, wid * 0.56);
          }
        }
        ctx.restore();
        if (idsOn) {
          ctx.fillStyle = "rgba(244, 245, 247, 0.72)";
          ctx.font = "500 9px IBM Plex Mono, monospace";
          ctx.textAlign = "left";
          ctx.fillText(`#${v.track_id}`, x + 7, y - 5);
        }
        hits.current.push({
          x,
          y,
          text: `${v.cls.replace("_", " ")} #${v.track_id}${curConfig.scale_verified ? ` · ${v.speed_mps.toFixed(1)} m/s` : ""}`,
        });
      }

      // 7. Latest 3 active PET conflict crosshairs (full 12 remain clickable in Conflict list)
      const recent = curFrame?.pet_events?.slice(-3) ?? [];
      const pulse = reducedMotion ? 0 : (now % 1300) / 1300;
      recent.forEach((e) => {
        const [x, y] = pos([e.x_m, e.y_m]);
        const ringColor = e.pet_sec < 0.9 ? "#ef4444" : "#f59e0b";

        ctx.strokeStyle = hexAlpha(ringColor, 0.9);
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(x, y, 5 + pulse * 6, 0, 2 * Math.PI);
        ctx.stroke();

        ctx.fillStyle = ringColor;
        ctx.beginPath();
        ctx.arc(x, y, 2, 0, 2 * Math.PI);
        ctx.fill();

        const tag = `${e.pet_sec.toFixed(1)}s`;
        ctx.font = "600 9.5px IBM Plex Mono, monospace";
        const tw = ctx.measureText(tag).width + 8;
        ctx.fillStyle = "rgba(8, 9, 12, 0.88)";
        ctx.beginPath();
        ctx.roundRect(x + 8, y - 8, tw, 15, 3);
        ctx.fill();
        ctx.strokeStyle = hexAlpha(ringColor, 0.65);
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = ringColor;
        ctx.textAlign = "left";
        ctx.fillText(tag, x + 12, y + 2.5);

        hits.current.unshift({
          x,
          y,
          text:
            e.classes.join(" / ") +
            " · #" +
            e.track_ids.join(" / #") +
            (e.verified ? " · verified PET < 1.5s · " : " · candidate · ") +
            e.pet_sec.toFixed(2) +
            (e.verified ? " s · " : " playback s · ") +
            e.delta_psi_deg.toFixed(0) +
            "°",
        });
      });

      // 8. Architectural scale bar (bottom-left) & overlay key (bottom-right)
      const barPx = step * k;
      const bx = 14;
      const by = h - 14;
      ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(bx, by - 3);
      ctx.lineTo(bx, by);
      ctx.lineTo(bx + barPx, by);
      ctx.lineTo(bx + barPx, by - 3);
      ctx.stroke();
      ctx.fillStyle = "#8e94a0";
      ctx.font = "500 10px IBM Plex Mono, monospace";
      ctx.textAlign = "left";
      ctx.fillText(`${step} m`, bx + barPx + 7, by + 1);

      ctx.textAlign = "right";
      ctx.fillStyle = "rgba(34, 197, 94, 0.85)";
      ctx.fillText("┄ Virtual lane", w - 98, by + 1);
      ctx.fillStyle = "rgba(245, 158, 11, 0.88)";
      ctx.fillText("◎ PET < 1.5s", w - 14, by + 1);

      if (recent.length && !reducedMotion) id = requestAnimationFrame(draw);
    }

    const schedule = () => {
      cancelAnimationFrame(id);
      draw(performance.now());
    };
    scheduleRef.current = schedule;

    const observer = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      size = rect
        ? ({ width: rect.width, height: rect.height } as DOMRect)
        : canvas.getBoundingClientRect();
      schedule();
    });
    observer.observe(canvas);
    schedule();
    return () => {
      scheduleRef.current = null;
      observer.disconnect();
      cancelAnimationFrame(id);
    };
  }, []);

  useEffect(() => {
    renderRef.current = {
      frame,
      config,
      advice,
      showLanes,
      showTrails,
      showIds,
    };
    scheduleRef.current?.();
  }, [frame, config, advice, showLanes, showTrails, showIds]);

  return (
    <div className="bev">
      <canvas
        ref={ref}
        aria-label="Metric radar with oriented footprints, virtual lanes and near-miss markers"
        onPointerLeave={() => setTip("")}
        onPointerMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          setTip(
            hits.current.find(
              (p) =>
                Math.hypot(e.clientX - r.left - p.x, e.clientY - r.top - p.y) <
                18,
            )?.text ?? "",
          );
        }}
      />
      {tip && <output>{tip}</output>}
    </div>
  );
}
