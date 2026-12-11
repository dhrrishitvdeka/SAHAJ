from threading import Lock
from time import monotonic

import cv2

from backend.tracking import Tracker

from .causal_gate import CausalGate
from .gaze_estimator import GazeEstimator
from .road_tracker import ScaleTTC, azimuth, flow_expands


class Engine1:
    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.tracker = None
        self.estimator = GazeEstimator(model_dir)
        self.lock = Lock()
        self.last_gaze = None
        self.last_eye_closure = float("-inf")
        self.reset()

    def reset(self):
        self.previous = None
        self.boxes = {}
        self.scales = {}
        self.last_seen = {}
        self.gate = CausalGate()
        if self.tracker:
            self.tracker.reset()

    def reset_session(self):
        with self.estimator.lock:
            self.estimator.blinks.clear()
            self.estimator.offset = 0.0
            self.estimator.calibration = None
        with self.lock:
            self.last_gaze = None
            self.last_eye_closure = float("-inf")

    def calibrate(self):
        self.estimator.calibrate_center()

    def cabin(self, frame, t):
        gaze = self.estimator.sample(frame, t)
        with self.lock:
            self.last_gaze = t, gaze
            if gaze["eyes_closed"]:
                self.last_eye_closure = t
        display = cv2.flip(frame, 1)
        angle = gaze["fused_gaze_deg"]
        label = "No face" if angle is None else f"Gaze {angle:+.1f} deg"
        cv2.putText(display, label, (14, 32), 0, 0.7, (80, 230, 170), 2)
        return display

    def gaze(self):
        return self.observation()[1]

    def observation(self):
        with self.lock:
            if self.last_gaze and monotonic() - self.last_gaze[0] <= 0.5:
                return (*self.last_gaze, self.last_eye_closure)
        return (
            None,
            {
                "eyes_closed": None,
                "fused_gaze_deg": None,
                "head_yaw_deg": None,
                "iris_offset_deg": None,
                "perclos_30s": 0.0,
                "fallback_mode": "NO_FACE_FAILSAFE",
                "adaptive_cone_deg": 24.0,
                "calibrating": False,
                "calibrated_offset_deg": self.estimator.offset,
            },
            self.last_eye_closure,
        )

    def road(self, frame, t):
        if self.tracker is None:
            self.tracker = Tracker(self.model_dir)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        display = frame.copy()
        tracks, commands, boxes = [], [], {}
        detections = self.tracker.detect(frame)
        observed_at, gaze, last_eye_closure = self.observation()
        now = monotonic()
        self.gate.cooldowns = {
            k: v for k, v in self.gate.cooldowns.items() if now - v[0] < 1.5
        }
        self.gate.shadow = {
            k: v for k, v in self.gate.shadow.items() if now - v[0] < 1.5
        }
        frame_h, frame_w = frame.shape[:2]
        for idx, cls, box in detections:
            x1, y1, x2, y2 = box
            if (
                cls in {"car", "truck", "bus"}
                and (x2 - x1) >= 0.70 * frame_w
                and y1 >= 0.65 * frame_h
                and y2 >= 0.92 * frame_h
            ):
                continue
            boxes[idx] = box
            self.last_seen[idx] = t
            angle = azimuth((x1 + x2) / 2, frame_w)
            expanding = flow_expands(self.previous, gray, self.boxes.get(idx))
            if idx not in self.scales:
                self.scales[idx] = ScaleTTC()
            ttc = self.scales[idx].update(box, t, angle, expanding)
            state, dwell, cmd = self.gate.update(
                idx, now, angle, ttc, gaze, observed_at, last_eye_closure
            )
            if cmd:
                commands.append(cmd)
            tracks.append(
                {
                    "track_id": idx,
                    "cls": cls,
                    "bbox": box,
                    "azimuth_deg": angle,
                    "ttc_sec": ttc,
                    "state": state,
                    "dwell_seen_ms": dwell,
                }
            )
            color = {
                "TTC_UNAVAILABLE": (145, 145, 145),
                "CLEAR": (175, 160, 140),
                "SEEN_SILENT": (163, 229, 0),
                "UNSEEN_ALERT": (0, 138, 255),
                "HARD_FLOOR_OVERRIDE": (92, 59, 255),
            }[state]
            cv2.rectangle(display, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            badge = f"{cls} #{idx}" if ttc is None else f"{cls} {ttc:.1f}s {state}"
            cv2.putText(
                display, badge, (int(x1), max(17, int(y1) - 5)), 0, 0.48, color, 2
            )
        self.previous, self.boxes = gray, boxes
        for idx in list(self.scales):
            if idx not in boxes and (
                t - self.last_seen.get(idx, t) > 0.25 or t < self.last_seen.get(idx, t)
            ):
                del self.scales[idx]
                self.last_seen.pop(idx, None)
                self.gate.close(idx)
        return display, {
            "timestamp": t,
            "tracks": tracks,
            "audio_cmd": commands,
            "gaze": gaze,
            **self.gate.metrics(),
        }

    def close(self):
        self.estimator.close()
