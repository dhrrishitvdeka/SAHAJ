import numpy as np
import pytest

from backend.engine1_gaze.causal_gate import CausalGate
from backend.engine3_iccc.service import Engine3
from backend.main import Station
from backend.schemas import Engine3FramePayload
from backend.tier3_loop.world_state import WorldState
from backend.video_source import Frame


def test_same_cabin_sample_cannot_accumulate_dwell():
    gate = CausalGate()
    gaze = {"fused_gaze_deg": 0, "fallback_mode": "NONE", "adaptive_cone_deg": 24}
    for wall in (1, 1.1, 1.25, 1.4):
        state, dwell, _ = gate.update(1, wall, 0, 2, gaze, observed_at=1)
        assert state == "UNSEEN_ALERT" and dwell == 0
    assert gate.update(1, 1.45, 0, None, gaze)[2] is None
    assert gate.update(1, 1.46, 0, 2, gaze)[2] is None
    assert gate.update(1, 1.47, 0, 0.7, gaze)[2]["urgent"]


def test_crossing_to_world_bus_with_geo(tmp_path):
    corners = [[0, 0], [10, 0], [10, 10], [0, 10]]
    config = {
        "image_size": [10, 10],
        "image_points": corners,
        "ground_points": corners,
        "geo_points": [[19 + y / 1e5, 72 + x / 1e5] for x, y in corners],
        "approaches": {},
        "exits": {},
        "phases": [],
    }
    bus = WorldState()
    engine = Engine3(
        tmp_path, config, lambda event: bus.add_pet("junction", "crossing", event)
    )
    detections = iter(
        [
            [(1, "car", (2, 0, 2, 3.5))],
            [(1, "car", (8, 0, 8, 3.5))],
            [(2, "person", (3.5, 0, 3.5, 2))],
            [(2, "person", (3.5, 0, 3.5, 8))],
        ]
    )

    class InputTracks:
        def detect(self, frame):
            return next(detections)

    engine.tracker = InputTracks()
    try:
        for t in [0, 0.25, 1.2, 1.45]:
            _, data = engine.frame(np.zeros((10, 10, 3), dtype=np.uint8), t)
            frame = Engine3FramePayload.model_validate(data)
        event = frame.pet_events[0]
        assert event.verified is False
        replay = engine.replay(event.event_id)
        assert len(replay["frames"]) == 2
        assert all(
            f["image"].startswith("data:image/jpeg;base64,") for f in replay["frames"]
        )
        assert engine.replay("expired") is None
        assert event.pet_sec == pytest.approx(1.2 + 0.25 / 2.1 - 0.5 / 2.1)
        (hotspot,) = bus.snapshot()["hotspots"]
        assert hotspot["junction"] == "junction" and hotspot["classes"] == [
            "car",
            "person",
        ]
        assert hotspot["lat"] == pytest.approx(19 + 3 / 1e5, abs=1e-8)
        assert hotspot["lng"] == pytest.approx(72 + 3.5 / 1e5, abs=1e-8)
    finally:
        engine.close()


def test_replayed_clip_keeps_only_current_pass_hotspots():
    station = Station()
    channel = station.channels["engine3"]
    channel.clip = "demo.avi"
    event = {
        "track_ids": [1, 2],
        "classes": ["car", "person"],
        "timestamp": 0.1,
        "x_m": 1.0,
        "y_m": 2.0,
        "pet_sec": 0.8,
        "delta_psi_deg": 30.0,
    }
    station.bus.add_pet(station.junction, "another.avi", event)
    station.bus.add_friction("other", b"x")
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    class TwoPasses:
        error = None
        playing = True
        epoch = 0

        def read(self, seq):
            if seq == 1:
                channel.stop.set()
                return None
            self.epoch = seq + 1
            return Frame(seq + 1, self.epoch, 0.1, image)

        def close(self):
            pass

    def frame(img, t):
        station.publish(event)
        return img, {
            "timestamp": t,
            "junction": channel.engine.config,
            "tracks": [],
            "pet_events": [event],
            "lanes": [],
            "phases": [],
        }

    channel.source = TwoPasses()
    channel.engine.frame = frame
    try:
        channel._run()
        snapshot = station.bus.snapshot()
        assert [h["clip"] for h in snapshot["hotspots"]] == ["another.avi", "demo.avi"]
        assert snapshot["hotspots"][-1]["id"] == 5
        assert len(snapshot["friction_tokens"]) == 1
    finally:
        station.close()
