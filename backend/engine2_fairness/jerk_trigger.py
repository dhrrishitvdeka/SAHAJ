from collections import deque

import cv2
import numpy as np


class JerkTrigger:
    """Dimensionless g-equivalent image-motion proxy, normalized at 320 x 180."""

    def __init__(self, smooth_window: int = 1):
        self.prev = None
        self.t = self.expansion = None
        self.value = 0.0
        self.last_trigger = float("-inf")
        self.smooth_window = max(1, int(smooth_window))
        self._raw_buf: deque[float] = deque(maxlen=self.smooth_window)

    def update(self, frame, t):
        previous_value = self.value
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 180))
        dt = t - self.t if self.t is not None else 0
        if self.prev is not None and 0 < dt <= 0.5:
            flow = cv2.calcOpticalFlowFarneback(
                self.prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            pitch = max(0.0, -float(np.median(flow[12:75, :, 1])) / dt)
            y, x = np.mgrid[105:175, 30:290]
            dx, dy = x - 160, y - 86
            road = flow[105:175, 30:290]
            expansion = (
                float(
                    np.median(
                        (road[:, :, 0] * dx + road[:, :, 1] * dy) / (dx * dx + dy * dy)
                    )
                )
                / dt
            )
            drop = (
                max(0.0, (self.expansion - expansion) / dt)
                if self.expansion is not None
                else 0.0
            )
            raw = min(2.0, pitch / 120 + drop / 8)
            if self.smooth_window > 1:
                self._raw_buf.append(raw)
                raw = float(np.median(self._raw_buf))
            self.value = 0.65 * raw + 0.35 * self.value
            self.expansion = expansion
        else:
            self.expansion, self.value = None, 0.0
            self._raw_buf.clear()
        self.prev, self.t = gray, t
        fire = previous_value < 0.40 <= self.value and t - self.last_trigger >= 4
        if fire:
            self.last_trigger = t
        return self.value, fire
