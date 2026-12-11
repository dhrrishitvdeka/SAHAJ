import logging
from pathlib import Path
from threading import Condition, Event, Lock, RLock, Thread
from time import monotonic

import cv2

from .engine1_gaze.service import Engine1
from .engine3_iccc.service import Engine3
from .video_source import Frame, VideoSource

logger = logging.getLogger(__name__)


def jpeg(frame):
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return encoded.tobytes()


class SequentialVideoSource:
    """One capture owner for prerecorded clips, delivering every frame sequentially."""

    def __init__(self, path: Path):
        self.path = path
        self.cv = Condition()
        self.latest_frame = None
        self.playing = True
        self.pending_seek = None
        self.duration = 0.0
        self.error = None
        self.epoch = self.sequence = self.consumed_seq = 0
        self.stopped = False
        self.thread = Thread(
            target=self._run, daemon=True, name=f"capture-seq-{path.name}"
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
            if after > self.consumed_seq:
                self.consumed_seq = after
                self.cv.notify_all()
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
        try:
            cap = cv2.VideoCapture(str(self.path))
            if not cap.isOpened():
                raise OSError(f"Cannot open {self.path.name}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if 0 < fps <= 240 else 30.0
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.duration = count / fps
            frame_idx = 0
            deadline = monotonic()
            while True:
                with self.cv:
                    waiting = not self.playing and self.pending_seek is None
                    self.cv.wait_for(
                        lambda: (
                            self.stopped
                            or self.pending_seek is not None
                            or (self.playing and self.consumed_seq >= self.sequence)
                        )
                    )
                    if self.stopped:
                        break
                    seek, self.pending_seek = self.pending_seek, None
                    epoch = self.epoch
                if waiting or seek is not None:
                    deadline = monotonic()
                elif monotonic() < deadline:
                    with self.cv:
                        self.cv.wait_for(
                            lambda: (
                                self.stopped
                                or self.pending_seek is not None
                                or not self.playing
                            ),
                            timeout=max(0.0, deadline - monotonic()),
                        )
                        if self.stopped:
                            break
                        if self.pending_seek is not None or not self.playing:
                            continue
                if seek is not None:
                    target = min(max(0, round(seek * fps)), max(0, count - 1))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                    ok, frame = cap.read()
                    if not ok:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = cap.read()
                        if not ok:
                            raise OSError("Capture stopped delivering frames")
                        idx = 0
                    else:
                        pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
                        idx = max(0, int(round(pos)) - 1) if pos > 0 else target
                    stamp = idx / fps
                    frame_idx = idx + 1
                else:
                    ok, frame = cap.read()
                    if not ok:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = cap.read()
                        if not ok:
                            raise OSError("Capture stopped delivering frames")
                        with self.cv:
                            if self.epoch != epoch:
                                continue
                            self.epoch += 1
                            epoch = self.epoch
                        frame_idx = 0
                    stamp = frame_idx / fps
                    frame_idx += 1
                with self.cv:
                    if epoch != self.epoch or self.stopped:
                        continue
                    self.sequence += 1
                    self.latest_frame = Frame(self.sequence, epoch, stamp, frame)
                    self.cv.notify_all()
                deadline = max(monotonic(), deadline) + 1 / fps
        except (OSError, cv2.error, ValueError) as exc:
            with self.cv:
                self.error = str(exc)
                self.latest_frame = None
                self.cv.notify_all()
        finally:
            if cap is not None:
                cap.release()


class Channel:
    def __init__(self, engine, schema, on_epoch=None):
        self.engine, self.schema = engine, schema
        self.lock = RLock()
        self._pub_lock = Lock()
        self.stop = Event()
        self.source = None
        self.clip = None
        self.worker = None
        self.packet = {}
        self.image = None
        self.error = None
        self.recent_audio = ()
        self.current_epoch = None
        self.on_epoch = on_epoch

        self.viewers = 0

    def viewer(self, delta):
        with self.lock:
            self.viewers = max(0, self.viewers + delta)
            if self.viewers == 0 and self.source and self.source.playing:
                if isinstance(self.engine, Engine1):
                    for idx in tuple(self.engine.gate.memory):
                        self.engine.gate.close(idx)
                    self.recent_audio = ()
                self.source.control(False)

    def control(self, path: Path | None, playing, seek):
        with self.lock:
            if path is not None and (
                path.name != self.clip or self.error or self.source.error
            ):
                if self.source:
                    self.source.close()
                new_source = (
                    SequentialVideoSource(path)
                    if isinstance(self.engine, Engine3)
                    else VideoSource(path)
                )
                with self._pub_lock:
                    self.source = new_source
                    self.clip = path.name
                self.clear()
            if self.source is None:
                raise ValueError("Select a clip first")
            if seek is not None:
                self.clear()
            if isinstance(self.engine, Engine1) and playing is False:
                for idx in tuple(self.engine.gate.memory):
                    self.engine.gate.close(idx)
                self.recent_audio = ()
            self.source.control(playing, seek)
            if not self.worker or not self.worker.is_alive():
                self.stop.clear()
                self.worker = Thread(
                    target=self._run, daemon=True, name=f"vision-{self.schema.__name__}"
                )
                self.worker.start()

    def clear(self):
        self.engine.reset()
        self.recent_audio = ()
        with self._pub_lock:
            self.packet, self.image, self.error, self.current_epoch = {}, None, None, None

    def _run(self):
        source, seq = None, -1
        while not self.stop.is_set():
            if source is not self.source:
                source, seq = self.source, -1
            item = source.read(seq)
            processed = False
            with self.lock:
                if source is not self.source:
                    continue
                if source.error:
                    with self._pub_lock:
                        self.error = source.error
                        self.image, self.packet = None, {}
                    return
                if item is None or source.epoch != item.epoch:
                    continue
                seq = item.sequence
                try:
                    if self.current_epoch != item.epoch:
                        self.engine.reset()
                        if self.on_epoch:
                            self.on_epoch(self.clip)
                        self.recent_audio = ()
                        with self._pub_lock:
                            self.packet = {}
                        self.current_epoch = item.epoch
                    if isinstance(self.engine, Engine1):
                        image, data = self.engine.road(item.image, item.time)
                    else:
                        image, data = self.engine.frame(item.image, item.time)
                    if source.epoch != item.epoch:
                        continue
                    published = self.schema.model_validate(data).model_dump(
                        mode="json", exclude_none=False
                    )
                    if isinstance(self.engine, Engine1):
                        now = monotonic()
                        self.recent_audio = tuple(
                            (at, cmd) for at, cmd in self.recent_audio if now - at < 0.5
                        )
                        if source.playing:
                            self.recent_audio += tuple(
                                (now, cmd) for cmd in published["audio_cmd"]
                            )
                    encoded = jpeg(image)
                    with self._pub_lock:
                        self.packet = published
                        self.image = encoded
                    processed = True
                except Exception as exc:
                    logger.exception("Frame processing failed for %s", self.clip)
                    with self._pub_lock:
                        self.error = f"{type(exc).__name__}: {exc}"
                        self.image, self.packet = None, {}
                    source.control(False)
                    return
            if processed and isinstance(self.engine, Engine3):
                self.stop.wait(0.015)

    def snapshot(self):
        # Atomically read published references without contending on inference lock.
        with self._pub_lock:
            src, clip, data, err = self.source, self.clip, self.packet, self.error
        playing = bool(src and src.playing and not err)
        status = (
            "error"
            if err
            else "idle"
            if not src
            else "loading"
            if not data
            else "running"
            if playing
            else "paused"
        )
        return dict(
            **data,
            status=status,
            error=err,
            playing=playing,
            clip=clip,
            position_sec=data.get("timestamp", 0),
            duration_sec=src.duration if src else 0,
        )

    def close(self):
        self.stop.set()
        if self.source:
            self.source.close()
        if self.worker:
            self.worker.join()
        self.engine.close()


class Cabin:
    def __init__(self, engine):
        self.engine = engine
        self.lock = RLock()
        self.source = None
        self.worker = None
        self.users = 0
        self.error = self.image = None

    def acquire(self):
        with self.lock:
            self.users += 1
            if self.users == 1:
                self.source = VideoSource()
                self.image = self.error = None
                self.worker = Thread(
                    target=self._run,
                    args=(self.source,),
                    daemon=True,
                    name="face-landmarker",
                )
                self.worker.start()

    def _run(self, source):
        seq = -1
        while not source.stopped:
            item = source.read(seq)
            if source.error:
                self.error = source.error
                break
            if item:
                seq = item.sequence
                try:
                    self.image = jpeg(self.engine.cabin(item.image, item.time))
                except Exception as exc:
                    logger.exception("Cabin inference failed")
                    self.error = f"Cabin inference: {exc}"
                    break
        self.image = None
        if self.error:
            source.close()

    def release(self):
        with self.lock:
            self.users = max(0, self.users - 1)
            if not self.users:
                self.close()

    def close(self):
        if self.source:
            self.source.close()
        if self.worker:
            self.worker.join()
        self.source = self.worker = self.image = None
