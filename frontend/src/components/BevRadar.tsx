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
      ctx.strokeStyle = "rgba(255, 255, 255, 0.07)";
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
      for (const [zones, color] of [
        [config.approaches, "#80b9ff"],
        [config.exits, "#bba2ff"],
      ] as const) {
        Object.entries(zones).forEach(([name, poly]) => {
          path(poly);
          ctx.closePath();
          ctx.fillStyle = color + "18";
          ctx.fill();
          ctx.strokeStyle = color + "80";
          ctx.stroke();
          const [x, y] = pos(
            poly.reduce<Point>(
              (s, p) => [s[0] + p[0] / poly.length, s[1] + p[1] / poly.length],
              [0, 0],
            ),
          );
          ctx.fillStyle = color;
          ctx.font = "11px sans-serif";
          ctx.textAlign = "center";
          ctx.fillText(name, x, y);
        });
      }
      for (const lane of frame?.lanes ?? []) {
        path(lane.points);
        ctx.strokeStyle = "rgba(34, 197, 94, 0.14)";
        ctx.lineWidth = 2 * lane.half_width_m * k;
        ctx.stroke();
        ctx.strokeStyle = "#22c55e";
        ctx.lineWidth = 1.4;
        ctx.setLineDash([6, 4]);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      for (const v of frame?.tracks ?? []) {
        const [x, y] = pos([v.x_m, v.y_m]);
        ctx.save();
        ctx.translate(x, y);
        ctx.rotate((-v.heading_deg * Math.PI) / 180);
        ctx.fillStyle = colors[v.cls];
        ctx.fillRect(
          (-v.footprint_l_m * k) / 2,
          (-v.footprint_w_m * k) / 2,
          v.footprint_l_m * k,
          v.footprint_w_m * k,
        );
        ctx.restore();
      }
      hits.current = [];
      for (const e of frame?.pet_events?.slice(-12) ?? []) {
        const [x, y] = pos([e.x_m, e.y_m]),
          pulse = window.matchMedia("(prefers-reduced-motion: reduce)").matches
            ? 0
            : (now % 1000) / 1000;
        ctx.strokeStyle = e.pet_sec < 0.9 ? "#ef4444" : "#f59e0b";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(x, y, 7 + pulse * 7, 0, 2 * Math.PI);
        ctx.stroke();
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
      ctx.fillStyle = "#6f7582";
      ctx.font = "11px IBM Plex Mono, monospace";
      ctx.textAlign = "left";
      ctx.fillText("Grid " + step + " m", 12, h - 12);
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
