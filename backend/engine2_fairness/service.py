import itertools
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import time
from uuid import uuid4

import cv2

from backend.engine1_gaze.service import Engine1
from backend.tier3_loop.zen_router import DEMO_BRAKE
from backend.tracking import Tracker

from .causal_vlm import CausalVLM
from .contact_sheet import contact_sheet
from .dispute_locker import DisputeLocker
from .friction import FrictionToken
from .jerk_trigger import JerkTrigger
from .ring_buffer import RingBuffer, Sample


def evidence_window(path, t, buffer):
    """Read missing pre/post-roll from the same recording, including when paused."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise OSError("Cannot reopen clip for evidence")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not fps > 0 or count <= 0:
            raise ValueError("Clip timing unavailable")
        samples = []
        last_index = -1
        decoded = None
        for i in range(90):
            target = t - 2.5 + i / 30
            idx = min(count - 1, max(0, round(target * fps)))
            stamp = idx / fps
            candidate = min(buffer, key=lambda f: abs(f.ts - stamp)) if buffer else None
            if candidate and abs(candidate.ts - stamp) < 0.4 / fps:
                frame = candidate.frame
            else:
                if idx != last_index:
                    if idx != last_index + 1:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, raw = cap.read()
                    if not ok:
                        raise OSError("Incomplete dispute window")
                    decoded = cv2.resize(raw, (640, 360), interpolation=cv2.INTER_AREA)
                    last_index = idx
                frame = decoded
            samples.append(Sample(stamp, frame, {}))
        return samples
    finally:
        cap.release()


class Engine2:
    def __init__(self, models, locker_root, bus, gaze):
        self.models, self.bus, self.gaze = models, bus, gaze
        self.locker = DisputeLocker(locker_root)
        self.vlm = CausalVLM()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dispute")
        self.lock = Lock()
        self.started = deque(maxlen=500)
        self.job = None
        self.latest = None
        self.problem = None
        self.path = None
        self.road = None
        self.reset()

    def reset(self):
        self.ring = RingBuffer()
        self.trigger = JerkTrigger(smooth_window=5)
        self.wave = []
        self.last_ts = None

    def reset_demo(self):
        with self.lock:
            self.latest = self.problem = None
            self.started.clear()
        self.reset()

    def frame(self, frame, t):
        value, fire = self.trigger.update(frame, t)
        gaze = self.gaze()
        angle = gaze["fused_gaze_deg"]
        attending = (
            None
            if angle is None
            else bool(abs(angle) <= 24 and not gaze["eyes_closed"])
        )
        self.ring.append(t, frame, {"g": value, "gaze_on_road": attending})
        self.last_ts = t
        self.wave = (self.wave + [{"t": t, "g": round(value, 3)}])[-120:]
        if fire:
            self.start(t, manual=False)
        return frame, {"timestamp": t, "decel_g_equiv": value, "waveform": self.wave}

    def start(self, t=None, manual=True):
        if self.path is None or self.last_ts is None:
            raise ValueError("Play a clip before triggering")
        t = self.last_ts if t is None else t
        key = (self.path.name, round(t))
        with self.lock:
            if self.job and not self.job.done():
                if manual:
                    raise ValueError("Evidence processing is already in progress")
                return None
            if not manual and key in self.started:
                return None
            self.started.append(key)
            self.problem = None
            eid = uuid4().hex
            self.trigger.last_trigger = self.last_ts
            self.job = self.pool.submit(
                self._process,
                eid,
                self.path,
                t,
                self.ring.dump_window(),
                manual,
                self.bus.generation,
            )
        return eid

    def facts(self, samples, buffer, t):
        if self.road is None:
            self.road = Engine1(self.models)
            self.road.tracker = Tracker(
                self.models, extra_classes={"cow": "cow", "dog": "dog"}
            )
        self.road.reset()
        lead = None
        last_angles = {}
        lateral = None
        animal_hits = {}
        motion = JerkTrigger()
        peak = 0.0
        for i, s in enumerate(samples[:76]):
            if i and s.ts == samples[i - 1].ts:
                continue
            g, _ = motion.update(s.frame, s.ts)
            peak = max(peak, g)
            if i % 2 and i not in (15, 75):
                continue
            _, road = self.road.road(s.frame, s.ts)
            frame_h = max(1, s.frame.shape[0])
            for tr in road["tracks"]:
                a = tr["azimuth_deg"]
                box_h = tr["bbox"][3] - tr["bbox"][1]
                old = last_angles.get(tr["track_id"])
                if old is not None and abs(old) > 15 and abs(a) <= 15 and s.ts >= t - 2:
                    lateral = tr["cls"]
                if (
                    tr["cls"] in {"cow", "dog"}
                    and s.ts >= t - 2
                    and abs(a) <= 42
                    and box_h >= 0.12 * frame_h
                ):
                    tid = tr["track_id"]
                    prev_cnt, prev_cls = animal_hits.get(tid, (0, tr["cls"]))
                    chosen = "cow" if "cow" in (prev_cls, tr["cls"]) else tr["cls"]
                    animal_hits[tid] = (prev_cnt + 1, chosen)
                    if prev_cnt + 1 >= 2 and lateral not in {"cow", "dog"}:
                        lateral = chosen
                    elif prev_cnt + 1 >= 2 and chosen == "cow":
                        lateral = "cow"
                if (
                    abs(s.ts - (t - 2)) <= 0.1
                    and abs(a) <= 15
                    and tr["ttc_sec"] is not None
                ):
                    lead = min(lead or 10, tr["ttc_sec"])
                last_angles[tr["track_id"]] = a
        observed = weighted = 0.0
        for a, b in itertools.pairwise(buffer):
            dt = max(0.0, min(b.ts, t, a.ts + 0.2) - max(a.ts, t - 2))
            if a.telemetry["gaze_on_road"] is not None:
                observed += dt
                weighted += dt * a.telemetry["gaze_on_road"]
        peak = max([peak] + [s.telemetry["g"] for s in buffer if t - 0.5 <= s.ts <= t])
        return {
            "peak_decel_g": round(peak, 3),
            "gaze_on_road_pct_last_2s": round(100 * weighted / observed, 1)
            if observed
            else None,
            "gaze_observed_s": round(observed, 3),
            "new_lateral_track_entered_corridor": lateral is not None,
            "lateral_class": lateral,
            "lead_vehicle_ttc_t_minus_2s": lead,
        }

    def _process(self, eid, path, t, buffer, manual, generation):
        try:
            samples = evidence_window(path, t, buffer)
            evidence = RingBuffer(samples)
            jpeg = contact_sheet(evidence.extract_keyframes(t))
            facts = self.facts(samples, buffer, t)
            verdict = self.vlm.classify(jpeg, facts)
            telemetry = dict(
                **facts,
                clip=path.name,
                trigger_ts_s=t,
                trigger_source="manual" if manual else "optical_flow",
                first_source_s=samples[0].ts,
                last_source_s=samples[-1].ts,
            )
            meta = self.locker.save(
                eid, [s.frame for s in samples], jpeg, telemetry, verdict.model_dump()
            )
            receipt = meta["receipt_sha256"]
            if not self.locker.verify(eid)["valid"]:
                raise OSError("Receipt verification failed before ledger publication")
            token = (
                FrictionToken.make(
                    DEMO_BRAKE, verdict.root_cause, facts["peak_decel_g"], time()
                )
                if verdict.verdict == "DEFENSIVE_EVASION"
                else None
            )
            with self.lock:
                if generation == self.bus.generation:
                    item = self.bus.complete_event(
                        generation, eid, receipt, verdict, token
                    )
                    self.latest = dict(event_id=eid, friction=item, **meta)
        except Exception as exc:
            import logging

            logging.getLogger(__name__).exception("Dispute processing failed")
            with self.lock:
                if generation == self.bus.generation:
                    self.problem = f"{type(exc).__name__}: {exc}"

    def progress(self):
        with self.lock:
            return {
                "processing": bool(self.job and not self.job.done()),
                "event": self.latest,
                "event_error": self.problem,
            }

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        if self.road:
            self.road.close()
