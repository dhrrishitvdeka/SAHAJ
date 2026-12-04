import json
import sys
import tempfile
from collections import Counter, defaultdict
from math import atan2, degrees, hypot, sqrt
from pathlib import Path
from time import time

import cv2
import numpy as np
import torch
from sklearn.cluster import DBSCAN

torch.set_num_threads(4)
cv2.setNumThreads(2)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.engine1_gaze.road_tracker import flow_expands
from backend.engine1_gaze.service import Engine1
from backend.engine2_fairness.causal_vlm import CausalVLM
from backend.engine2_fairness.contact_sheet import contact_sheet
from backend.engine2_fairness.dispute_locker import DisputeLocker
from backend.engine2_fairness.friction import FrictionToken
from backend.engine2_fairness.jerk_trigger import JerkTrigger
from backend.engine2_fairness.ring_buffer import RingBuffer
from backend.engine2_fairness.service import Engine2, evidence_window
from backend.engine3_iccc.service import Engine3
from backend.engine3_iccc.virtual_lanes import angle_diff, cluster_lanes, resample
from backend.tier3_loop.world_state import WorldState
from backend.tier3_loop.zen_router import DEMO_BRAKE, ZenRouter


def read_video_frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield idx, idx / fps, frame
            idx += 1
    finally:
        cap.release()


def diagnose_engine1():
    print("\n" + "=" * 72)
    print("A. ENGINE 1 DIAGNOSTIC (data/clips/clip1_gaze_hazards.mp4)")
    print("=" * 72)
    clip_path = ROOT / "data/clips/clip1_gaze_hazards.mp4"
    e1 = Engine1(ROOT / "models")

    episodes: dict[int, list[dict]] = defaultdict(list)
    window_obs: dict[str, list[dict]] = defaultdict(list)
    manifest = json.loads((clip_path.parent / "MANIFEST.json").read_text())
    events = next(c for c in manifest["clips"] if c["filename"] == clip_path.name)[
        "key_events"
    ]
    windows = [(e["label"], e["start_s"], e["end_s"]) for e in events]
    # Hand-marked visible target extents in a 400x225 preview of the source.
    anchors = [
        (
            "motorcycle",
            [
                (0.5, (330, 71, 400, 180)),
                (1.8, (265, 74, 302, 149)),
                (3, (239, 75, 262, 128)),
            ],
        ),
        (
            "motorcycle",
            [
                (10, (131, 77, 157, 135)),
                (13.5, (81, 78, 128, 159)),
                (15, (0, 73, 76, 183)),
            ],
        ),
        (
            "car",
            [
                (14, (370, 120, 400, 180)),
                (14.9, (296, 83, 400, 214)),
                (17.5, (252, 80, 329, 138)),
            ],
        ),
        (
            "motorcycle",
            [
                (18, (358, 126, 400, 213)),
                (19, (299, 82, 350, 167)),
                (21.5, (256, 80, 278, 117)),
            ],
        ),
        (
            "truck",
            [
                (25, (203, 70, 226, 104)),
                (28, (212, 64, 244, 111)),
                (29.9, (223, 55, 267, 124)),
            ],
        ),
    ]
    off_path = []
    try:
        for _, t, frame in read_video_frames(clip_path):
            prev_gray = e1.previous
            prev_boxes = dict(e1.boxes)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            _, data = e1.road(frame, t)
            for tr in data["tracks"]:
                tid = tr["track_id"]
                ttc = tr["ttc_sec"]
                x1, y1, x2, y2 = tr["bbox"]
                scale = sqrt(max(1.0, x2 - x1) * max(1.0, y2 - y1))
                exp = flow_expands(prev_gray, gray, prev_boxes.get(tid))
                rec = {
                    "bbox": tr["bbox"],
                    "t": t,
                    "track_id": tid,
                    "cls": tr["cls"],
                    "ttc": ttc,
                    "bearing": tr["azimuth_deg"],
                    "scale": scale,
                    "flow_expands": exp,
                    "state": tr["state"],
                }
                if ttc is not None and (ttc <= 2.8 or ttc < 0.9):
                    episodes[tid].append(rec)
                    # At 23 s the white vehicle is beyond the left median.
                    if abs(t - 23) <= 0.12 and match_box(
                        rec["bbox"], (45, 88, 81, 113)
                    ):
                        off_path.append((round(t, 2), tid))
                for label, ws, we in windows:
                    if ws <= t <= we:
                        window_obs[label].append(rec)
    finally:
        e1.close()

    print("\nHazard episodes (ttc_sec <= 2.8 or < 0.9) grouped by track_id:")
    print(
        f"{'track_id':>8}  {'cls':<14}  {'t_start_s':>9}  {'t_end_s':>7}  {'min_ttc_s':>9}  {'mean_bearing_deg':>16}  {'frames':>6}"
    )
    for tid in sorted(episodes):
        rows = episodes[tid]
        cls = Counter(r["cls"] for r in rows).most_common(1)[0][0]
        t_start = rows[0]["t"]
        t_end = rows[-1]["t"]
        min_ttc = min(r["ttc"] for r in rows)
        mean_brg = float(np.mean([r["bearing"] for r in rows]))
        print(
            f"{tid:>8}  {cls:<14}  {t_start:>9.2f}  {t_end:>7.2f}  {min_ttc:>9.2f}  {mean_brg:>+16.2f}  {len(rows):>6}"
        )

    print("\nMANIFEST Window Summary:")
    for event, (label, ws, we), (cls, points) in zip(events, windows, anchors):
        hits = []
        sign = -1 if event["side"] == "left" else 1
        for row in window_obs[label]:
            if (
                row["cls"] != cls
                or row["bearing"] * sign <= 0
                or row["ttc"] is None
                or row["ttc"] > 2.8
            ):
                continue
            box = [
                np.interp(row["t"], [p[0] for p in points], [p[1][i] for p in points])
                for i in range(4)
            ]
            if match_box(row["bbox"], box):
                hits.append(row)
        print(
            f"[{'PASS' if hits else 'FAIL'}] {label}: {len(hits)} target-matched samples"
        )
    print("Off-path white car across divider near 23s:", off_path)


def match_box(full, anchor):
    a, b, c, d = np.asarray(full) / 3.2
    x, y, u, v = anchor
    overlap = max(0, min(c, u) - max(a, x)) * max(0, min(d, v) - max(b, y))
    union = (c - a) * (d - b) + (u - x) * (v - y) - overlap
    return union > 0 and overlap / union >= 0.25


def find_local_peaks(
    series: list[tuple[float, float]], min_sep_s: float = 0.35, top_k: int = 5
):
    sorted_pts = sorted(series, key=lambda x: x[1], reverse=True)
    peaks = []
    for t, val in sorted_pts:
        if all(abs(t - pt) >= min_sep_s for pt, _ in peaks):
            peaks.append((t, val))
            if len(peaks) >= top_k:
                break
    return peaks


def diagnose_engine2():
    print("\n" + "=" * 72)
    print(
        "B. ENGINE 2 DIAGNOSTIC (clip2_defensive_brake.mp4 & clip3_avoidable_risk.mp4)"
    )
    print("=" * 72)
    cache_dir = ROOT / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        {
            "name": "clip2_defensive_brake.mp4",
            "baseline_win": (0.0, 4.5),
            "event_win": (5.0, 9.0),
            "trigger_ts": 7.0,
            "sheet_out": cache_dir / "clip2_sheet.jpg",
        },
        {
            "name": "clip3_avoidable_risk.mp4",
            "baseline_win": (0.0, 9.5),
            "event_win": (9.5, 13.5),
            "trigger_ts": 11.5,
            "sheet_out": cache_dir / "clip3_sheet.jpg",
        },
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        bus = WorldState()
        router = ZenRouter()
        before_routes = router.routes(bus.snapshot())
        locker = DisputeLocker(Path(tmpdir))
        e1 = Engine1(ROOT / "models")
        e2 = Engine2(ROOT / "models", Path(tmpdir), bus, e1.gaze)
        vlm = CausalVLM()
        try:
            for spec in specs:
                path = ROOT / "data/clips" / spec["name"]
                trig = JerkTrigger(smooth_window=5)
                rb = RingBuffer()
                series: list[tuple[float, float]] = []
                fires: list[tuple[float, float]] = []
                buf_at_t = None

                for _, t, frame in read_video_frames(path):
                    val, fire = trig.update(
                        cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA), t
                    )
                    rb.append(t, frame, {"g": val, "gaze_on_road": None})
                    series.append((t, val))
                    if fire:
                        fires.append((t, val))
                    if buf_at_t is None and t >= spec["trigger_ts"]:
                        buf_at_t = rb.dump_window()

                if buf_at_t is None:
                    buf_at_t = rb.dump_window()

                b0, b1 = spec["baseline_win"]
                e0, e1w = spec["event_win"]
                base_vals = [x for x in series if b0 <= x[0] <= b1]
                evt_vals = [x for x in series if e0 <= x[0] <= e1w]
                base_max = max(base_vals, key=lambda x: x[1])
                evt_max = max(evt_vals, key=lambda x: x[1])
                top_peaks = find_local_peaks(series, min_sep_s=0.35, top_k=5)

                print(f"\n--- {spec['name']} ---")
                print(
                    f"Baseline [{b0:.1f}s-{b1:.1f}s] max decel_g_equiv: {base_max[1]:.4f} @ {base_max[0]:.2f}s"
                )
                print(
                    f"Event    [{e0:.1f}s-{e1w:.1f}s] max decel_g_equiv: {evt_max[1]:.4f} @ {evt_max[0]:.2f}s"
                )
                print(
                    "Top 5 local decel_g_equiv peaks (>=0.35s apart): "
                    + ", ".join(f"{v:.4f}@{t:.2f}s" for t, v in top_peaks)
                )
                print(
                    "Auto-trigger fired (>=0.40): "
                    + (
                        "YES at " + ", ".join(f"{t:.2f}s ({v:.4f})" for t, v in fires)
                        if fires
                        else "NO"
                    )
                )

                t_trig = spec["trigger_ts"]
                samples = evidence_window(path, t_trig, buf_at_t)
                evidence = RingBuffer(samples)
                jpeg = contact_sheet(evidence.extract_keyframes(t_trig))
                spec["sheet_out"].write_bytes(jpeg)
                facts = e2.facts(samples, buf_at_t, t_trig)
                verdict = vlm.classify(jpeg, facts)

                eid = f"diag_{spec['name'].split('_')[0]}"
                telemetry = dict(
                    **facts,
                    clip=spec["name"],
                    trigger_ts_s=t_trig,
                    trigger_source="manual",
                    first_source_s=samples[0].ts,
                    last_source_s=samples[-1].ts,
                )
                meta = locker.save(
                    eid,
                    [s.frame for s in samples],
                    jpeg,
                    telemetry,
                    verdict.model_dump(),
                )
                verify_res = locker.verify(eid)

                tok = (
                    FrictionToken.make(
                        DEMO_BRAKE, verdict.root_cause, facts["peak_decel_g"], time()
                    )
                    if verdict.verdict == "DEFENSIVE_EVASION"
                    else None
                )
                bus.complete_event(
                    bus.generation, eid, meta["receipt_sha256"], verdict, tok
                )
                after_routes = router.routes(bus.snapshot())

                print(f"Saved contact sheet: {spec['sheet_out']} ({len(jpeg)} bytes)")
                print(f"Engine2 facts @ t={t_trig:.1f}s: {json.dumps(facts)}")
                print(f"Review verdict @ t={t_trig:.1f}s:")
                print(verdict.model_dump_json(indent=2))
                print(
                    f"DisputeLocker SHA-256 verify: valid={verify_res['valid']} sha={meta['receipt_sha256'][:16]}..."
                )
                if tok is not None:
                    wire = tok.wire()
                    print(
                        f"Emitted FrictionToken byte length: {len(wire)} bytes | wire={wire.decode()}"
                    )
                else:
                    print("Emitted FrictionToken: NONE")
                print(
                    f"Tier 3 Routes: fastest_stress={before_routes['fastest_route']['stress_score']}->{after_routes['fastest_route']['stress_score']}, "
                    f"zen_nodes={after_routes['zen_route']['nodes']}, avoided={after_routes['avoided_hazards']}"
                )
        finally:
            e2.close()
            e1.close()


def sector_name(deg: float) -> str:
    # 8 compass sectors centered at 0, 45, 90, 135, 180/-180, -135, -90, -45
    names = [
        "E (0 deg)",
        "NE (+45 deg)",
        "N (+90 deg)",
        "NW (+135 deg)",
        "W (+/-180 deg)",
        "SW (-135 deg)",
        "S (-90 deg)",
        "SE (-45 deg)",
    ]
    idx = int(((deg + 22.5) % 360.0) // 45.0)
    return names[idx]


def diagnose_engine3():
    print("\n" + "=" * 72)
    print("C. ENGINE 3 DIAGNOSTIC (data/clips/clip4_junction_a.mp4)")
    print("=" * 72)
    clip_path = ROOT / "data/clips/clip4_junction_a.mp4"
    temp_config = json.loads((ROOT / "data/configs/junctions.json").read_text())[
        "junction_a"
    ]

    pet_log: list[dict] = []
    e3 = Engine3(ROOT / "models", temp_config, lambda ev: pet_log.append(ev))

    track_cls: dict[int, Counter] = defaultdict(Counter)
    track_pts: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
    moving_speeds: list[float] = []
    all_xs: list[float] = []
    all_ys: list[float] = []
    phase_stats: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    try:
        for _, t, frame in read_video_frames(clip_path):
            _, data = e3.frame(frame, t)
            for p in data["phases"]:
                pid = p["phase_id"]
                phase_stats[pid]["up"].append(p["upstream_occ"])
                phase_stats[pid]["down"].append(p["downstream_occ"])
                phase_stats[pid]["press"].append(p["pressure"])
            for tr in data["tracks"]:
                tid = tr["track_id"]
                track_cls[tid][tr["cls"]] += 1
                x, y = tr["x_m"], tr["y_m"]
                all_xs.append(x)
                all_ys.append(y)
                track_pts[tid].append((x, y, t))
                if tr["speed_mps"] > 0.5:
                    moving_speeds.append(tr["speed_mps"])

        if e3.future:
            e3.future.result()

        # Run cluster_lanes on recent 200 paths (exact Engine3 call) and also inspect DBSCAN member counts
        paths_recent = [list(p) for p in list(e3.paths.values())[-200:]]
        lanes_recent = cluster_lanes(paths_recent)
        all_paths = [list(p) for p in e3.paths.values()]
        lanes_all = cluster_lanes(all_paths)

        # Compute cluster sample counts & dominant headings directly on all_paths
        valid_paths = [v for p in all_paths if (v := resample(p)) is not None]
        lane_counts = {}
        if len(valid_paths) >= 3:
            lines = np.array(valid_paths)
            direction = lines[:, -1] - lines[:, 0]
            heading = np.degrees(np.arctan2(direction[:, 1], direction[:, 0]))
            distances = np.array(
                [np.linalg.norm(lines - line, axis=2).mean(axis=1) for line in lines]
            )
            distances[angle_diff(heading[:, None], heading) > 45.0] = 999.0
            labels = DBSCAN(eps=1.8, min_samples=3, metric="precomputed").fit_predict(
                distances
            )
            for lbl in set(labels) - {-1}:
                lane_counts[int(lbl)] = int((labels == lbl).sum())
    finally:
        e3.close()

    # Unique tracked agents and class breakdown
    agent_classes = Counter(c.most_common(1)[0][0] for c in track_cls.values())
    print(f"\nTotal unique tracked agents: {len(track_cls)}")
    print("Class breakdown:", dict(sorted(agent_classes.items(), key=lambda x: -x[1])))

    # Speed stats
    if moving_speeds:
        arr_s = np.array(moving_speeds)
        p25, med, p75, p90 = np.percentile(arr_s, [25, 50, 75, 90])
        print(
            f"Moving detection speed stats (speed > 0.5 m/s, n={len(arr_s)}): "
            f"p25={p25:.2f}, median={med:.2f}, p75={p75:.2f}, p90={p90:.2f} nominal map units/playback s (scale and clock unverified)"
        )
    else:
        print("Moving detection speed stats: no samples > 0.5 m/s")

    # Projected (x_m, y_m) percentiles
    xs_arr, ys_arr = np.array(all_xs), np.array(all_ys)
    print(
        f"Projected x_m (n={len(xs_arr)}): min={xs_arr.min():.2f}, p10={np.percentile(xs_arr, 10):.2f}, "
        f"p90={np.percentile(xs_arr, 90):.2f}, max={xs_arr.max():.2f}"
    )
    print(
        f"Projected y_m (n={len(ys_arr)}): min={ys_arr.min():.2f}, p10={np.percentile(ys_arr, 10):.2f}, "
        f"p90={np.percentile(ys_arr, 90):.2f}, max={ys_arr.max():.2f}"
    )

    # Dominant traffic flow directions: 8 compass sectors (45-deg bins)
    sector_tracks: dict[str, list[tuple[tuple[float, float], tuple[float, float]]]] = (
        defaultdict(list)
    )
    for tid, pts in track_pts.items():
        if len(pts) < 2:
            continue
        x0, y0, _ = pts[0]
        x1, y1, _ = pts[-1]
        if hypot(x1 - x0, y1 - y0) < 2.0:
            continue
        hdg = degrees(atan2(y1 - y0, x1 - x0))
        sector_tracks[sector_name(hdg)].append(((x0, y0), (x1, y1)))

    print(
        "\nDominant traffic flow directions (net displacement >= 2.0 m, 8 compass sectors):"
    )
    for sec in sorted(sector_tracks, key=lambda s: -len(sector_tracks[s])):
        items = sector_tracks[sec]
        starts = np.array([a for a, _ in items])
        ends = np.array([b for _, b in items])
        print(
            f"  {sec:<16}: count={len(items):>3} | "
            f"avg_entry=({starts[:, 0].mean():.2f}, {starts[:, 1].mean():.2f}) -> "
            f"avg_exit=({ends[:, 0].mean():.2f}, {ends[:, 1].mean():.2f})"
        )

    print(
        f"\nDBSCAN virtual lanes: {len(lanes_recent)} (last-200 paths), {len(lanes_all)} (all {len(all_paths)} paths, {len(valid_paths)} >= 8m)"
    )
    for lane in lanes_all:
        pts = np.asarray(lane["points"])
        hdg = degrees(atan2(pts[-1, 1] - pts[0, 1], pts[-1, 0] - pts[0, 0]))
        cnt = lane_counts.get(lane["lane_id"], -1)
        print(
            f"  lane_id={lane['lane_id']}: heading={hdg:+.1f} deg ({sector_name(hdg)}), "
            f"samples={cnt}, half_width_m={lane['half_width_m']:.2f}, "
            f"start=({pts[0, 0]:.2f},{pts[0, 1]:.2f}) -> end=({pts[-1, 0]:.2f},{pts[-1, 1]:.2f})"
        )

    print(
        f"\nPromoted crossing candidates: {len(pet_log)}; unverified visits: {e3.pet.unverified_candidates}; time basis: playback seconds"
    )
    for ev in pet_log[:20]:
        lat_str = f" ({ev['lat']:.5f}, {ev['lng']:.5f})" if "lat" in ev else ""
        print(
            f"  ts={ev['timestamp']:.2f}s | cell=({ev['x_m']:.2f}, {ev['y_m']:.2f}){lat_str} | "
            f"PET={ev['pet_sec']:.3f}s | {ev['classes'][0]} (#{ev['track_ids'][0]}) vs "
            f"{ev['classes'][1]} (#{ev['track_ids'][1]}) | delta_psi={ev['delta_psi_deg']:.1f} deg"
        )
    print("\nMax-Pressure Phase Summary:")
    for pid, st in phase_stats.items():
        print(
            f"  {pid}: up_mean={np.mean(st['up']):.3f}, up_peak={np.max(st['up']):.3f} | "
            f"down_mean={np.mean(st['down']):.3f}, down_peak={np.max(st['down']):.3f} | "
            f"pressure_peak={np.max(st['press']):.3f}"
        )


if __name__ == "__main__":
    diagnose_engine1()
    diagnose_engine2()
    diagnose_engine3()
