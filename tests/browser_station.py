"""Launch an isolated station with real weights and repeatable camera input for browser tests."""

import os
import sys
from pathlib import Path

import cv2
import uvicorn

import ultralytics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brake_fixtures import write_brake

from backend import main, runtime
from backend.video_source import VideoSource


def write_clip(path, frame):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 15, (640, 480))
    if not writer.isOpened():
        raise RuntimeError("MJPEG fixture encoder unavailable")
    try:
        for _ in range(90):
            writer.write(cv2.resize(frame, (640, 480)))
    finally:
        writer.release()


if __name__ == "__main__":
    assets = Path(ultralytics.__file__).parent / "assets"
    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY"):
        os.environ.pop(key, None)
    temporary = ROOT / "tests/.generated"
    temporary.mkdir(exist_ok=True)
    main.CLIPS = Path(temporary)
    main.DISPUTES = Path(temporary) / "disputes"
    write_brake(main.CLIPS / "clip2_defensive_brake.mp4", True)
    write_brake(main.CLIPS / "clip3_avoidable_risk.mp4", False)
    cabin = main.CLIPS / "cabin.avi"
    write_clip(cabin, cv2.imread(str(assets / "zidane.jpg"))[:, 650:])
    write_clip(main.CLIPS / "junction.avi", cv2.imread(str(assets / "bus.jpg")))

    # Only the capture device is replaced. Both inference pipelines run normally.
    class CabinFixture(VideoSource):
        def read(self, after):
            from dataclasses import replace
            from time import monotonic

            item = super().read(after)
            return replace(item, time=monotonic()) if item else None

    runtime.VideoSource = lambda path=None: (
        VideoSource(path) if path else CabinFixture(cabin)
    )
    uvicorn.run(main.app, host="127.0.0.1", port=18745, log_level="warning")
