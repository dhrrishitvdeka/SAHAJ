"""Deterministic generated road images for algorithm and browser tests."""

import cv2
import numpy as np


def road_frame(t, defensive=True):
    frame = np.full((360, 640, 3), 105, np.uint8)
    frame[:145] = [166, 176, 181]
    cv2.line(frame, (80, 359), (282, 145), (185, 185, 185), 3)
    cv2.line(frame, (560, 359), (358, 145), (185, 185, 185), 3)
    if defensive and t >= 2:
        size = min(65, int(15 + (t - 2) * 50))
        cv2.ellipse(
            frame, (320, 254), (size, int(size * 0.45)), 0, 0, 360, (27, 27, 27), -1
        )
    return frame


def write_brake(path, defensive):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
    if not out.isOpened():
        raise RuntimeError("Cannot encode fixture")
    try:
        for i in range(180):
            out.write(road_frame(i / 30, defensive))
    finally:
        out.release()
