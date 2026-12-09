import cv2
import numpy as np


def pressures(config, tracks):
    zones = [
        (group, name, np.asarray(poly, np.float32))
        for group in ("approaches", "exits")
        for name, poly in sorted(config[group].items())
    ]
    loads = {(group, name): 0.0 for group, name, _ in zones}
    for track in tracks:
        if track["cls"] == "person":
            continue
        for group, name, poly in zones:
            if cv2.pointPolygonTest(poly, (track["x_m"], track["y_m"]), False) >= 0:
                loads[group, name] += track["footprint_l_m"] * track["footprint_w_m"]
                break
    for group, name, poly in zones:
        loads[group, name] = min(1.0, loads[group, name] / cv2.contourArea(poly))
    result = []
    for phase in config["phases"]:
        u, d = (
            loads["approaches", phase["upstream"]],
            loads["exits", phase["downstream"]],
        )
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
