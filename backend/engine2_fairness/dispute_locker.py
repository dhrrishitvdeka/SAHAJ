import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import cv2
import imageio_ffmpeg


def canonical(data):
    return json.dumps(
        data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def digest(path, telemetry, verdict):
    with path.open("rb") as stream:
        h = hashlib.file_digest(stream, "sha256")
    h.update(canonical(telemetry))
    h.update(canonical(verdict))
    return h.hexdigest()


class DisputeLocker:
    def __init__(self, root: Path):
        self.root = root

    def save(self, event_id, frames, sheet, telemetry, verdict):
        if len(frames) != 90:
            raise ValueError("Expected 90 frames at 30 fps")
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            base = Path(tmp) / event_id
            mp4 = base.with_suffix(".mp4")
            h, w = frames[0].shape[:2]
            codec = "H.264"
            try:
                cmd = [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "-s",
                    f"{w}x{h}",
                    "-r",
                    "30",
                    "-i",
                    "pipe:0",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(mp4),
                ]
                subprocess.run(
                    cmd,
                    input=b"".join(f.tobytes() for f in frames),
                    capture_output=True,
                    timeout=20,
                    check=True,
                )
            except (OSError, RuntimeError, subprocess.SubprocessError):
                writer = cv2.VideoWriter(
                    str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h)
                )
                if not writer.isOpened():
                    raise OSError("H.264 and MP4V encoding failed")
                try:
                    for f in frames:
                        writer.write(f)
                finally:
                    writer.release()
                codec = "MP4V (browser playback varies)"
            receipt = digest(mp4, telemetry, verdict)
            manifest = {
                "receipt_sha256": receipt,
                "telemetry": telemetry,
                "verdict": verdict,
                "codec": codec,
            }
            base.with_suffix(".jpg").write_bytes(sheet)
            base.with_suffix(".json").write_bytes(canonical(manifest))
            for suffix in (".mp4", ".jpg", ".json"):
                os.replace(base.with_suffix(suffix), self.root / (event_id + suffix))
            return manifest

    def verify(self, event_id):
        meta = json.loads((self.root / (event_id + ".json")).read_bytes())
        actual = digest(
            self.root / (event_id + ".mp4"), meta["telemetry"], meta["verdict"]
        )
        return {"valid": actual == meta["receipt_sha256"], "receipt_sha256": actual}
