import logging
from pathlib import Path
from threading import Event, RLock, Thread
from time import monotonic

import cv2

from .engine1_gaze.service import Engine1
from .video_source import VideoSource

logger = logging.getLogger(__name__)


def jpeg(frame):
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return encoded.tobytes()


class Channel:
    def __init__(self, engine, schema, on_epoch=None):
        self.engine, self.schema = engine, schema
        self.lock = RLock()
        self.stop = Event()
        self.source = None
        self.clip = None
        self.worker = None
        self.packet = {}
        self.image = None
        self.error = None
        self.sequence = 0
        self.recent_audio = ()
        self.current_epoch = None
        self.on_epoch = on_epoch

        self.viewers = 0

    def viewer(self, delta):
        with self.lock:
            self.viewers += delta
            if self.viewers == 0 and self.source and self.source.playing:
                self.source.control(False)

    def control(self, path: Path | None, playing, seek):
        with self.lock:
            if path is not None and (
                path.name != self.clip or self.error or self.source.error
            ):
                if self.source:
                    self.source.close()
                self.source = VideoSource(path)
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
        self.packet, self.image, self.error, self.current_epoch = {}, None, None, None
        self.sequence += 1

    def _run(self):
        source, seq = None, -1
        while not self.stop.is_set():
            if source is not self.source:
                source, seq = self.source, -1
            item = source.read(seq)
            with self.lock:
                if source is not self.source:
                    continue
                if source.error:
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
                        self.packet = {}
                        self.current_epoch = item.epoch
                    if isinstance(self.engine, Engine1):
                        image, data = self.engine.road(item.image, item.time)
                    else:
                        image, data = self.engine.frame(item.image, item.time)
                    if source.epoch != item.epoch:
                        continue
                    self.packet = self.schema.model_validate(data).model_dump(
                        mode="json", exclude_none=False
                    )
                    if isinstance(self.engine, Engine1):
                        now = monotonic()
                        self.recent_audio = tuple(
                            (at, cmd) for at, cmd in self.recent_audio if now - at < 0.5
                        )
                        if source.playing:
                            self.recent_audio += tuple(
                                (now, cmd) for cmd in self.packet["audio_cmd"]
                            )
                    self.image = jpeg(image)
                    self.sequence += 1
                except Exception as exc:
                    logger.exception("Frame processing failed for %s", self.clip)
                    self.error = f"{type(exc).__name__}: {exc}"
                    self.image, self.packet = None, {}
                    source.control(False)
                    return

    def snapshot(self):
        # The worker publishes complete dictionaries and JPEGs by reference.
        src, data, err = self.source, self.packet, self.error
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
            clip=self.clip,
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
