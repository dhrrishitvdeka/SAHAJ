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
  const ref = useRef<HTMLCanvasElement>(null),
    hits = useRef<{ x: number; y: number; text: string }[]>([]);
  const [tip, setTip] = useState("");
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
      function path(points: Point[]) {
        ctx.beginPath();
        points.forEach((p, i) => {
          const [x, y] = pos(p);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
      }
      // Subtle metric coordinate grid
      ctx.strokeStyle = "rgba(255, 255, 255, 0.055)";
      ctx.lineWidth = 1;
      const step =
        5 * Math.max(1, Math.ceil(Math.max(maxX - minX, maxY - minY) / 250));
      for (let x = Math.ceil(minX / step) * step; x < maxX; x += step) {
        path([
          [x, minY],
          [x, maxY],
        ]);
        ctx.stroke();
      }
      for (let y = Math.ceil(minY / step) * step; y < maxY; y += step) {
        path([
          [minX, y],
          [maxX, y],
        ]);
        ctx.stroke();
      }
      // Approach & exit zones (subtle architectural wireframes)
      for (const [zones, stroke, fill] of [
        [config.approaches, "rgba(96, 165, 250, 0.35)", "rgba(96, 165, 250, 0.05)"],
        [config.exits, "rgba(167, 139, 250, 0.32)", "rgba(167, 139, 250, 0.045)"],
      ] as const) {
        Object.entries(zones).forEach(([name, poly]) => {
          path(poly);
          ctx.closePath();
          ctx.fillStyle = fill;
          ctx.fill();
          ctx.strokeStyle = stroke;
          ctx.lineWidth = 1;
          ctx.stroke();
          const [x, y] = pos(
            poly.reduce<Point>(
              (s, p) => [s[0] + p[0] / poly.length, s[1] + p[1] / poly.length],
              [0, 0],
            ),
          );
          ctx.fillStyle = "rgba(244, 245, 247, 0.36)";
          ctx.font = "500 10px IBM Plex Mono, monospace";
          ctx.textAlign = "center";
          ctx.fillText(name.toUpperCase(), x, y + 3);
        });
      }
      // Virtual lane corridors
      for (const lane of frame?.lanes ?? []) {
        path(lane.points);
        ctx.strokeStyle = "rgba(34, 197, 94, 0.09)";
        ctx.lineWidth = Math.max(6, 2 * lane.half_width_m * k);
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.stroke();
        ctx.strokeStyle = "rgba(34, 197, 94, 0.78)";
        ctx.lineWidth = 1.25;
        ctx.setLineDash([5, 5]);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      // Oriented vehicle silhouettes (translucent fill + crisp wireframe + nose marker)
      for (const v of frame?.tracks ?? []) {
        const [x, y] = pos([v.x_m, v.y_m]);
        const col = colors[v.cls];
        ctx.save();
        ctx.translate(x, y);
        ctx.rotate((-v.heading_deg * Math.PI) / 180);
        if (v.cls === "person") {
          const r = Math.max(3.5, (v.footprint_l_m * k) / 2);
          ctx.beginPath();
          ctx.arc(0, 0, r, 0, Math.PI * 2);
          ctx.fillStyle = hexAlpha(col, 0.35);
          ctx.fill();
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.5;
          ctx.stroke();
        } else {
          const len = Math.max(8, v.footprint_l_m * k);
          const wid = Math.max(5, v.footprint_w_m * k);
          const rx = -len / 2;
          const ry = -wid / 2;
          const rad = Math.min(3, wid * 0.25);
          ctx.beginPath();
          ctx.roundRect(rx, ry, len, wid, rad);
          ctx.fillStyle = hexAlpha(col, 0.22);
          ctx.fill();
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.5;
          ctx.stroke();
          // Nose direction bar at front (+X edge)
          ctx.fillStyle = col;
          ctx.fillRect(len / 2 - 2.5, -wid * 0.26, 2.5, wid * 0.52);
        }
        ctx.restore();
      }
      // Promoted PET conflict markers
      hits.current = [];
      for (const e of frame?.pet_events?.slice(-12) ?? []) {
        const [x, y] = pos([e.x_m, e.y_m]),
          pulse = window.matchMedia("(prefers-reduced-motion: reduce)").matches
            ? 0
            : (now % 1200) / 1200;
        const ringColor = e.pet_sec < 0.9 ? "#ef4444" : "#f59e0b";
        ctx.strokeStyle = ringColor;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(x, y, 5 + pulse * 6, 0, 2 * Math.PI);
        ctx.stroke();
        ctx.fillStyle = ringColor;
        ctx.beginPath();
        ctx.arc(x, y, 2, 0, 2 * Math.PI);
        ctx.fill();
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
      }
      ctx.fillStyle = "#6b717e";
      ctx.font = "10.5px IBM Plex Mono, monospace";
      ctx.textAlign = "left";
      ctx.fillText("Grid " + step + " m", 12, h - 10);
      if (frame?.pet_events?.length) id = requestAnimationFrame(draw);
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
