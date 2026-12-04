import cv2
import numpy as np

FOOTPRINTS = {
    "person": (0.6, 0.6),
    "bicycle": (1.8, 0.6),
    "motorcycle": (1.9, 0.7),
    "auto_rickshaw": (2.6, 1.3),
    "car": (4.0, 1.7),
    "bus": (9.5, 2.5),
    "truck": (8.0, 2.4),
}


def normalize(points):
    p = np.asarray(points, dtype=float)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        raise ValueError("Four finite anchor pairs are required")
    center = p.mean(axis=0)
    span = np.linalg.norm(p - center, axis=1).mean()
    if span <= 1e-12:
        raise ValueError("Coincident anchors")
    k = np.sqrt(2.0) / span
    normalized = (p - center) * k
    if not cv2.isContourConvex(normalized.astype("float32")):
        raise ValueError("Select four convex corners in perimeter order")
    return normalized, np.array(
        [[k, 0, -k * center[0]], [0, k, -k * center[1]], [0, 0, 1.0]]
    )


def homography(source, dest):
    src, a = normalize(source)
    dst, b = normalize(dest)
    h, _ = cv2.findHomography(src, dst, cv2.RANSAC)
    if h is None or np.linalg.cond(h) > 1e8:
        raise ValueError("Singular homography")
    return np.linalg.solve(b, h @ a)


def project(h, point):
    q = h @ np.array([*point, 1.0])
    if abs(q[2]) < 1e-8:
        raise ValueError("Point lies on the projection horizon")
    return tuple(map(float, q[:2] / q[2]))


def contact(box):
    return (box[0] + box[2]) / 2, box[3]
