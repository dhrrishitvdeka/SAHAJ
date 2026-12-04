import time
from threading import Thread

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.main import app
from backend.tier3_loop.world_state import WorldState
from backend.video_source import VideoSource


def test_api_idle_and_calibration():
    with TestClient(app) as client:
        assert isinstance(client.get("/api/clips").json()["clips"], list)
        config = client.get("/api/engine3/config").json()
        payload = {
            "junction": config["junction"],
            "image_points": config["config"]["image_points"],
        }
        assert client.post("/api/engine3/homography", json=payload).status_code == 200
        assert (
            client.post(
                "/api/engine3/homography", json=payload | {"image_points": [[1, 1]] * 4}
            ).status_code
            == 422
        )
        assert client.get("/api/engine3/config").json() == config
        assert (
            client.post(
                "/api/engine1/playback", json={"clip": "../bad.mp4"}
            ).status_code
            == 404
        )
        for stream in ["engine1", "engine3", "tier3"]:
            with client.websocket_connect("/ws/" + stream) as ws:
                packet = ws.receive_json()
                if stream == "tier3":
                    assert packet == {
                        "version": 0,
                        "hotspots": [],
                        "friction_tokens": [],
                    }
                else:
                    assert packet["status"] == "idle" and packet["playing"] is False


def test_loop_pause_seek_and_latest_frame(tmp_path):
    path = tmp_path / "capture.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (64, 48))
    assert out.isOpened()
    for i in range(8):
        out.write(np.full((48, 64, 3), i * 22, np.uint8))
    out.release()
    src = VideoSource(path)
    try:
        first = src.read(-1)
        assert first is not None
        time.sleep(0.28)
        recent = src.read(first.sequence)
        assert recent.sequence >= first.sequence + 2
        src.control(False, 0.25)
        seek = src.read(-1)
        assert seek.epoch > first.epoch and seek.time == 0.25
        assert src.read(seek.sequence) is None
        src.control(True)
        end = time.monotonic() + 2
        seen = seek
        while seen.epoch == seek.epoch and time.monotonic() < end:
            seen = src.read(seen.sequence) or seen
        assert seen.epoch > seek.epoch
    finally:
        src.close()


def test_world_bus_concurrent_and_bounded():
    bus = WorldState(7)
    threads = [
        Thread(target=bus.add_friction, args=("engine2", bytes([i]))) for i in range(20)
    ]
    for worker in threads:
        worker.start()
    for worker in threads:
        worker.join()
    snap = bus.snapshot()
    assert snap["version"] == 20 and len(snap["friction_tokens"]) == 7
    snap["friction_tokens"].clear()
    assert len(bus.snapshot()["friction_tokens"]) == 7


def test_last_viewer_pauses_only_its_channel():
    from unittest.mock import Mock

    from backend.main import Station

    s = Station()
    a, b = s.channels["engine1"], s.channels["engine2"]
    a.source, b.source = Mock(playing=True), Mock(playing=True)
    try:
        a.viewer(1)
        a.viewer(1)
        b.viewer(1)
        a.viewer(-1)
        a.source.control.assert_not_called()
        a.viewer(-1)
        a.source.control.assert_called_once_with(False)
        b.source.control.assert_not_called()
    finally:
        s.close()
