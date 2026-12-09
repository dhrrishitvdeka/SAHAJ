from collections import deque
from math import atan2, degrees, radians, sqrt, tan

import cv2
import numpy as np


def azimuth(cx: float, width: int, fov_h_deg: float = 100.0) -> float:
    fx = width / (2 * tan(radians(fov_h_deg / 2)))
    return degrees(atan2(cx - width / 2, fx))


class ScaleTTC:
    """Fit inverse image scale over a short baseline to resist box-edge jitter."""

    def __init__(self):
        self.history = deque(maxlen=240)
        self.s = self.ds = None
        self.ttc = self.last_time = None
        self.growing = 0

    def update(self, box, t, angle, expanding):
        x1, y1, x2, y2 = box
        scale = sqrt(max(1, x2 - x1) * max(1, y2 - y1))
        if self.history and (t <= self.history[-1][0] or t - self.history[-1][0] > 0.6):
            self.__init__()
        self.history.append((t, 1 / scale))
        while t - self.history[0][0] > 0.65:
            self.history.popleft()
        dt = t - self.last_time if self.last_time is not None else 0.0
        self.last_time = t
        predicted_scale = scale if self.s is None else self.s + (self.ds or 0.0) * dt
        self.s = 0.25 * scale + 0.75 * predicted_scale
        if len(self.history) < 2:
            return None
        times, inv = np.asarray(self.history).T
        # At constant closing speed inverse scale is linear in time.
        centered = times - times.mean()
        slope = np.dot(centered, inv - inv.mean()) / np.dot(centered, centered)
        derivative = -slope * self.s**2
        predicted_ttc = None if self.ttc is None else self.ttc - dt
        predicted_ds = (
            self.s / predicted_ttc
            if predicted_ttc and predicted_ttc > 0.1
            else derivative
        )
        self.ds = 0.25 * derivative + 0.75 * predicted_ds
        self.growing = self.growing + 1 if self.ds > 0.5 else 0
        baseline = times[-1] - times[0]
        emergency = False
        if (
            expanding is None
            and self.growing >= 4
            and baseline >= 0.2
            and self.s / self.ds < 0.9
        ):
            # Require a coherent approach in raw measurements as well as in the filter.
            residual = inv - inv.mean() - slope * centered
            variance = np.sum((inv - inv.mean()) ** 2)
            emergency = (
                slope < 0
                and inv[-1] / -slope < 0.9
                and variance > 0
                and np.dot(residual, residual) <= 0.1 * variance
            )
        if (
            self.growing >= 4
            and abs(angle) <= 42
            and ((expanding and baseline >= 0.45) or emergency)
        ):
            estimate = self.s / self.ds
            # Small innovations are consistent with box jitter. Limit their influence
            # on the closing-speed prediction; large changes can signal real braking.
            if predicted_ttc and abs(estimate - predicted_ttc) < 0.12 * predicted_ttc:
                estimate = predicted_ttc + np.clip(
                    estimate - predicted_ttc, -0.7 * dt, 0.7 * dt
                )
                self.ds = self.s / estimate
            if emergency and estimate >= 0.9:
                self.ttc = None
                return None
            self.ttc = estimate
            return float(np.clip(estimate, 0.2, 10))
        self.ttc = None
        return None


def flow_expands(previous, current, previous_box):
    """Return None for insufficient evidence, False for measured non-expansion."""
    if previous is None or previous.shape != current.shape or previous_box is None:
        return None
    h, w = previous.shape
    x1, y1, x2, y2 = np.clip(previous_box, [0, 0, 0, 0], [w, h, w, h]).astype(int)
    dx, dy = round((x2 - x1) * 0.15), round((y2 - y1) * 0.15)
    x1, x2, y1, y2 = x1 + dx, x2 - dx, y1 + dy, y2 - dy
    if min(x2 - x1, y2 - y1) < 12:
        return None
    points = cv2.goodFeaturesToTrack(previous[y1:y2, x1:x2], 48, 0.015, 3)
    if points is None or len(points) < 4:
        return None
    points += np.float32([x1, y1])
    moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if moved is None:
        return None
    valid = status.ravel().astype(bool)
    if valid.sum() < 4:
        return None
    affine, mask = cv2.estimateAffinePartial2D(
        points[valid], moved[valid], method=cv2.RANSAC, ransacReprojThreshold=1.5
    )
    if affine is None or mask.sum() < max(4, valid.sum() * 0.6):
        return None
    return bool(np.linalg.norm(affine[:, 0]) > 1.001)
