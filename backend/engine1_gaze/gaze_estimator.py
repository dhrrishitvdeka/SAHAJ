import itertools
from collections import deque
from math import atan2, degrees, hypot
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from .causal_gate import cone


def head_yaw(matrix):
    rotation = np.asarray(matrix)[:3, :3]
    return -degrees(atan2(rotation[0, 2], hypot(rotation[1, 2], rotation[2, 2])))


def iris_offset(landmarks, gray):
    h, w = gray.shape
    offsets = []
    for mid, left, right in ((468, 33, 133), (473, 362, 263)):
        if len(landmarks) <= mid + 4:
            return None
        iris = landmarks[mid]
        lo, hi = sorted([landmarks[left].x, landmarks[right].x])
        span = hi - lo
        if span * w < 7 or not lo < iris.x < hi:
            return None
        center_y = int(iris.y * h)
        radius = max(2, round(span * w * 0.25))
        eye = gray[
            max(0, center_y - radius) : center_y + radius + 1,
            max(0, int(lo * w)) : int(hi * w) + 1,
        ]
        if eye.size < 12 or eye.std() < 7:
            return None
        offsets.append((iris.x - (lo + hi) / 2) / (span / 2))
    if abs(offsets[0] - offsets[1]) > 0.45:
        return None
    # Camera faces the driver. Its positive x points to road-left.
    return -25.0 * float(np.mean(offsets))


class GazeEstimator:
    def __init__(self, models: Path):
        self.models = models
        self.task = None
        self.blinks = deque()
        self.calibration = None
        self.offset = 0.0
        self.lock = Lock()
        self.last_ms = -1

    def calibrate_center(self):
        with self.lock:
            self.calibration = []

    def sample(self, frame, t):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if self.task is None:
            options = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_path=str(self.models / "face_landmarker.task")
                ),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            self.task = vision.FaceLandmarker.create_from_options(options)
        self.last_ms = max(self.last_ms + 1, int(t * 1000))
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        )
        result = self.task.detect_for_video(image, self.last_ms)
        yaw = iris = None
        closed = None
        if result.face_landmarks and result.facial_transformation_matrixes:
            yaw = head_yaw(result.facial_transformation_matrixes[0])
            weights = {c.category_name: c.score for c in result.face_blendshapes[0]}
            closed = min(weights["eyeBlinkLeft"], weights["eyeBlinkRight"]) > 0.55
            if not closed:
                iris = iris_offset(
                    result.face_landmarks[0], cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                )
        return self.observe(t, yaw, iris, closed)

    def observe(self, t, yaw, iris, closed):
        with self.lock:
            self.blinks.append((t, closed))
            while len(self.blinks) > 1 and self.blinks[1][0] <= t - 30:
                self.blinks.popleft()
            samples = list(self.blinks)
            intervals = [
                (max(0.0, min(end, start + 0.5) - max(start, t - 30)), blink)
                for (start, blink), (end, _) in itertools.pairwise(samples)
                if blink is not None
            ]
            duration = sum(dt for dt, _ in intervals)
            perclos = (
                sum(dt for dt, blink in intervals if blink) / duration
                if duration
                else 0.0
            )
            raw = None if yaw is None else yaw + (iris or 0.0)
            if self.calibration is not None:
                if raw is None:
                    self.calibration.clear()
                else:
                    self.calibration.append((t, raw))
                    if t - self.calibration[0][0] >= 1.0 and len(self.calibration) >= 3:
                        self.offset = float(np.mean([v for _, v in self.calibration]))
                        self.calibration = None
            mode = (
                "NO_FACE_FAILSAFE"
                if yaw is None
                else "HEAD_YAW_ONLY"
                if iris is None
                else "NONE"
            )
            return {
                "eyes_closed": closed,
                "fused_gaze_deg": None if raw is None else raw - self.offset,
                "head_yaw_deg": yaw,
                "iris_offset_deg": iris,
                "perclos_30s": perclos,
                "fallback_mode": mode,
                "adaptive_cone_deg": cone(perclos, mode),
                "calibrating": self.calibration is not None,
                "calibrated_offset_deg": self.offset,
            }

    def close(self):
        if self.task:
            self.task.close()
