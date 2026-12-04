from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Sample:
    ts: float
    frame: np.ndarray
    telemetry: dict


class RingBuffer:
    def __init__(self, samples=()):
        self.frames = deque(samples, maxlen=90)

    def append(self, ts, frame, telemetry):
        if self.frames and ts < self.frames[-1].ts:
            self.frames.clear()
        if self.frames and int(ts * 30 + 1e-6) == int(self.frames[-1].ts * 30 + 1e-6):
            return
        while self.frames and ts - self.frames[0].ts >= 3:
            self.frames.popleft()
        self.frames.append(
            Sample(
                ts,
                cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA),
                dict(telemetry),
            )
        )

    def dump_window(self):
        return tuple(self.frames)

    def extract_keyframes(self, trigger_ts_s):
        if not self.frames:
            raise ValueError("No road frames available")
        return [
            min(self.frames, key=lambda f: abs(f.ts - (trigger_ts_s - offset)))
            for offset in (2, 1, 0)
        ]
