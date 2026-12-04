import cv2
import numpy as np


def contact_sheet(samples):
    panels = []
    for delay, s in zip((2, 1, 0), samples, strict=True):
        panel = np.zeros((360, 512, 3), np.uint8)
        panel[:40] = (32, 18, 11)
        label = f"T - {delay:.1f}s" + (" (PEAK BRAKE)" if delay == 0 else "")
        cv2.putText(
            panel,
            f"{label}   |   clip {s.ts:.2f}s",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (235, 240, 244),
            1,
            cv2.LINE_AA,
        )
        panel[40:] = cv2.resize(s.frame, (512, 320))
        panels.append(panel)
    ok, encoded = cv2.imencode(
        ".jpg", np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 82]
    )
    if not ok:
        raise ValueError("Could not encode contact sheet")
    return encoded.tobytes()
