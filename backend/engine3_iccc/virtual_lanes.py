import numpy as np
from sklearn.cluster import DBSCAN


def angle_diff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def resample(path):
    p = np.asarray(path, dtype=float)
    if len(p) < 2:
        return None
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6]]
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if arc[-1] < 8.0:
        return None
    return np.column_stack(
        [np.interp(np.linspace(0, arc[-1], 15), arc, axis) for axis in p.T]
    )


def cluster_lanes(paths):
    valid = [v for p in paths if (v := resample(p)) is not None]
    if len(valid) < 3:
        return []
    lines = np.array(valid)
    direction = lines[:, -1] - lines[:, 0]
    heading = np.degrees(np.arctan2(direction[:, 1], direction[:, 0]))
    distances = np.array(
        [np.linalg.norm(lines - line, axis=2).mean(axis=1) for line in lines]
    )
    distances[angle_diff(heading[:, None], heading) > 45.0] = 999.0
    labels = DBSCAN(eps=1.8, min_samples=3, metric="precomputed").fit_predict(distances)
    result = []
    for label in sorted(set(labels) - {-1}):
        members = lines[labels == label]
        center = members.mean(axis=0)
        center[1:-1] = (center[:-2] + 2 * center[1:-1] + center[2:]) / 4
        tangent = np.gradient(center, axis=0)
        normal = tangent[:, ::-1] * [-1.0, 1.0]
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
        lateral = ((members - center) * normal).sum(axis=2)
        result.append(
            {
                "lane_id": int(label),
                "points": center.tolist(),
                "half_width_m": float(lateral.std() + 0.5),
            }
        )
    return result
