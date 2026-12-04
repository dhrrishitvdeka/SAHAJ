import cv2
import numpy as np


def occupancy(points, tracks):
    polygon = np.asarray(points, dtype=np.float32)
    area = cv2.contourArea(polygon)
    if area <= 1e-8:
        raise ValueError("Occupancy polygon has zero area")
    used = sum(
        v["footprint_l_m"] * v["footprint_w_m"]
        for v in tracks
        if v["cls"] != "person"
        and cv2.pointPolygonTest(polygon, (v["x_m"], v["y_m"]), False) >= 0
    )
    return min(1.0, used / area)


def pressures(config, tracks):
    upstream = {k: occupancy(p, tracks) for k, p in config["approaches"].items()}
    downstream = {k: occupancy(p, tracks) for k, p in config["exits"].items()}
    result = []
    for phase in config["phases"]:
        u, d = upstream[phase["upstream"]], downstream[phase["downstream"]]
        spill = d >= 0.75
        pressure = 0.0 if spill else max(0.0, u - d)
        advisory = (
            "Hold release. The exit is congested."
            if spill
            else "Consider green. The approach has excess demand."
            if pressure > 0
            else "Maintain phase. No excess upstream demand."
        )
        result.append(
            {
                "phase_id": phase["id"],
                "upstream_occ": u,
                "downstream_occ": d,
                "pressure": pressure,
                "spillback_active": spill,
                "advisory": advisory,
            }
        )
    return result
