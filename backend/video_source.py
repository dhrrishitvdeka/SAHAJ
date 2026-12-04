from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Thread
from time import monotonic

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    sequence: int
    epoch: int
    time: float
    image: np.ndarray


class VideoSource:
    """One capture owner, one replaceable frame slot, paced by source FPS."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self.cv = Condition()
        self.latest_frame = None
        self.playing = True
        self.pending_seek = None
        self.duration = 0.0
        self.error = None
        self.epoch = self.sequence = 0
        self.stopped = False
        self.thread = Thread(
            target=self._run, daemon=True, name=f"capture-{path or 'cabin'}"
        )
        self.thread.start()

    def control(self, playing=None, seek=None):
        with self.cv:
            if seek is not None:
                self.epoch += 1
                self.pending_seek = seek
                self.latest_frame = None
            if playing is not None:
                self.playing = playing
            self.cv.notify_all()

    def read(self, after):
        with self.cv:
            self.cv.wait_for(
                lambda: (
                    self.stopped
                    or self.error
                    or (self.latest_frame and self.latest_frame.sequence > after)
                ),
                timeout=0.2,
            )
            return (
                self.latest_frame
                if self.latest_frame and self.latest_frame.sequence > after
                else None
            )

    def close(self):
        with self.cv:
            self.stopped = True
            self.cv.notify_all()
        self.thread.join(timeout=3.0)

    def _run(self):
        cap = None
        directshow = False
        try:
            if self.path is None:
                cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                directshow = cap.isOpened()
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(0)
            else:
                cap = cv2.VideoCapture(str(self.path))
            if not cap.isOpened():
                raise OSError(
                    f"Cannot open {self.path.name if self.path else 'webcam 0'}"
                )
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if 0 < fps <= 240 else 30.0
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.path else 0
            self.duration = count / fps
            deadline = monotonic()
            while True:
                with self.cv:
                    waiting = not self.playing and self.pending_seek is None
                    self.cv.wait_for(
                        lambda: (
                            self.stopped
                            or self.playing
                            or self.pending_seek is not None
                        )
                    )
                    if self.stopped:
                        break
                    seek, self.pending_seek = self.pending_seek, None
                    epoch = self.epoch
                if waiting or seek is not None:
                    deadline = monotonic()
                if seek is not None:
                    cap.set(
                        cv2.CAP_PROP_POS_FRAMES,
                        min(round(seek * fps), max(0, count - 1)),
                    )
                ok, frame = cap.read()
                if not ok and directshow:
                    cap.release()
                    directshow = False
                    cap = cv2.VideoCapture(0)
                    ok, frame = cap.read()
                if not ok and self.path:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                    with self.cv:
                        if self.epoch != epoch:
                            continue
                        self.epoch += 1
                        epoch = self.epoch
                if not ok:
                    raise OSError("Capture stopped delivering frames")
                stamp = (
                    max(0, cap.get(cv2.CAP_PROP_POS_FRAMES) - 1) / fps
                    if self.path
                    else monotonic()
                )
                with self.cv:
                    if epoch != self.epoch or self.stopped:
                        continue
                    self.sequence += 1
                    self.latest_frame = Frame(self.sequence, epoch, stamp, frame)
                    self.cv.notify_all()
                    if self.path:
                        deadline = max(monotonic(), deadline + 1 / fps)
                        self.cv.wait_for(
                            lambda: (
                                self.stopped
                                or self.pending_seek is not None
                                or not self.playing
                            ),
                            timeout=max(0.0, deadline - monotonic()),
                        )
        except (OSError, cv2.error, ValueError) as exc:
            with self.cv:
                self.error = str(exc)
                self.latest_frame = None
                self.cv.notify_all()
        finally:
            if cap is not None:
                cap.release()
