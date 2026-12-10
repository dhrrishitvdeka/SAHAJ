import { useEffect, useRef, useState } from "react";
import type { Engine3Frame, Junction, Point, RoadClass } from "../types/sahaj";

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
}: {
  frame: Engine3Frame | null;
  config: Junction;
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

  useEffect(() => {
    const canvas = ref.current!,
      ctx = canvas.getContext("2d")!;
    const bounds = [
      ...config.ground_points,
      ...Object.values(config.approaches).flat(),
      ...Object.values(config.exits).flat(),
    ];
    const xs = bounds.map((p) => p[0]),
      ys = bounds.map((p) => p[1]);
    const minX = Math.min(...xs) - 3,
      maxX = Math.max(...xs) + 4,
      minY = Math.min(...ys) - 5,
      maxY = Math.max(...ys) + 3;
    let id = 0;

    function draw(now: number) {
      const { width: w, height: h } = canvas.getBoundingClientRect(),
        dpi = window.devicePixelRatio || 1;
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
      if (config.ground_points.length === 4) {
        tracePoly(config.ground_points);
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
        for (const gp of config.ground_points) {
          const [cx, cy] = pos(gp);
          ctx.beginPath();
          ctx.moveTo(cx - 4, cy);
          ctx.lineTo(cx + 4, cy);
          ctx.moveTo(cx, cy - 4);
          ctx.lineTo(cx, cy + 4);
          ctx.stroke();
        }
      }

      // 3. Approach (IN) & Exit (OUT) zones with non-colliding corner tags
      for (const [zones, kind, stroke, fill, textCol] of [
        [
          config.approaches,
          "IN",
          "rgba(96, 165, 250, 0.32)",
          "rgba(96, 165, 250, 0.045)",
          "rgba(147, 197, 253, 0.65)",
        ],
        [
          config.exits,
          "OUT",
          "rgba(167, 139, 250, 0.28)",
          "rgba(167, 139, 250, 0.04)",
          "rgba(196, 181, 253, 0.6)",
        ],
      ] as const) {
        Object.entries(zones).forEach(([name, poly]) => {
          tracePoly(poly);
          ctx.closePath();
          ctx.fillStyle = fill;
          ctx.fill();
          ctx.strokeStyle = stroke;
          ctx.lineWidth = 1;
          ctx.stroke();
          const screenPts = poly.map(pos);
          const minPx = Math.min(...screenPts.map((p) => p[0]));
          const minPy = Math.min(...screenPts.map((p) => p[1]));
          ctx.fillStyle = textCol;
          ctx.font = "500 9.5px IBM Plex Mono, monospace";
          ctx.textAlign = "left";
          ctx.fillText(`${name.toUpperCase()} · ${kind}`, minPx + 6, minPy + 12);
        });
      }

      // 4. Smooth directional virtual lanes with flow chevrons
      for (const lane of frame?.lanes ?? []) {
        if (lane.points.length < 2) continue;
        traceSmooth(lane.points);
        ctx.strokeStyle = "rgba(34, 197, 94, 0.075)";
        ctx.lineWidth = Math.min(34, Math.max(10, 1.5 * lane.half_width_m * k));
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.stroke();

        traceSmooth(lane.points);
        ctx.strokeStyle = "rgba(34, 197, 94, 0.72)";
        ctx.lineWidth = 1.35;
        ctx.setLineDash([5, 5]);
        ctx.stroke();
        ctx.setLineDash([]);

        // Flow direction chevrons along the lane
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
          ctx.lineWidth = 1.5;
          ctx.stroke();
          ctx.restore();
        }
      }

      // 5. Fading motion trails behind active tracks
      for (const v of frame?.tracks ?? []) {
        const pts = trails.current.get(v.track_id);
        if (!pts || pts.length < 2) continue;
        const col = colors[v.cls];
        for (let i = 1; i < pts.length; i++) {
          const a = pos(pts[i - 1]);
          const b = pos(pts[i]);
          const alpha = (i / pts.length) * 0.45;
          ctx.strokeStyle = hexAlpha(col, alpha);
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(a[0], a[1]);
          ctx.lineTo(b[0], b[1]);
          ctx.stroke();
        }
      }

      // 6. Oriented vehicle silhouettes (largest first so bikes/pedestrians stay visible on top)
      const visScale = config.scale_verified ? 1 : 0.62;
      const ordered = [...(frame?.tracks ?? [])].sort(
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
          const r = Math.max(4, (v.footprint_l_m * k * 0.85) / 2);
          ctx.beginPath();
          ctx.arc(0, 0, r, 0, Math.PI * 2);
          ctx.fillStyle = hexAlpha(col, 0.36);
          ctx.fill();
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.5;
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
          ctx.lineWidth = 1.5;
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
        // Matching #ID label for 1-to-1 verification with CCTV overlay
        ctx.fillStyle = "rgba(244, 245, 247, 0.72)";
        ctx.font = "500 9px IBM Plex Mono, monospace";
        ctx.textAlign = "left";
        ctx.fillText(`#${v.track_id}`, x + 7, y - 5);
      }

      // 7. Promoted PET conflict crosshairs with inline PET tag on latest 3
      hits.current = [];
      const recent = frame?.pet_events?.slice(-12) ?? [];
      recent.forEach((e, idx) => {
        const [x, y] = pos([e.x_m, e.y_m]),
          pulse = window.matchMedia("(prefers-reduced-motion: reduce)").matches
            ? 0
            : (now % 1300) / 1300;
        const ringColor = e.pet_sec < 0.9 ? "#ef4444" : "#f59e0b";
        const isFresh = idx >= recent.length - 3;

        ctx.strokeStyle = hexAlpha(ringColor, isFresh ? 0.9 : 0.45);
        ctx.lineWidth = isFresh ? 1.5 : 1.1;
        ctx.beginPath();
        ctx.arc(x, y, isFresh ? 5 + pulse * 6 : 5, 0, 2 * Math.PI);
        ctx.stroke();

        ctx.fillStyle = ringColor;
        ctx.beginPath();
        ctx.arc(x, y, 2, 0, 2 * Math.PI);
        ctx.fill();

        if (isFresh) {
          const tag = `${e.pet_sec.toFixed(1)}s`;
          ctx.font = "600 9.5px IBM Plex Mono, monospace";
          const tw = ctx.measureText(tag).width + 8;
          ctx.fillStyle = "rgba(8, 9, 12, 0.86)";
          ctx.beginPath();
          ctx.roundRect(x + 8, y - 8, tw, 15, 3);
          ctx.fill();
          ctx.strokeStyle = hexAlpha(ringColor, 0.65);
          ctx.lineWidth = 1;
          ctx.stroke();
          ctx.fillStyle = ringColor;
          ctx.textAlign = "left";
          ctx.fillText(tag, x + 12, y + 2.5);
        }

        hits.current.push({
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

      if (recent.length) id = requestAnimationFrame(draw);
    }

    const observer = new ResizeObserver(() => {
      cancelAnimationFrame(id);
      draw(performance.now());
    });
    observer.observe(canvas);
    draw(performance.now());
    return () => {
      observer.disconnect();
      cancelAnimationFrame(id);
    };
  }, [frame, config]);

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
