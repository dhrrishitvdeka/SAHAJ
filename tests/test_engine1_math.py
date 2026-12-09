from math import cos, radians, sin
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.engine1_gaze.causal_gate import CausalGate, cone
from backend.engine1_gaze.gaze_estimator import GazeEstimator, head_yaw
from backend.engine1_gaze.road_tracker import ScaleTTC, azimuth, flow_expands


def test_noisy_constant_closing_speed():
    rng = np.random.default_rng(22)
    tracker, estimates, truth = ScaleTTC(), [], []
    for i in range(76):
        t = i / 30
        scale = 800 / (4 - t)
        width, height = scale + rng.normal(0, 4, 2)
        value = tracker.update((0, 0, width, height), t, 0, True)
        if i >= 20:
            estimates.append(value)
            truth.append(4 - t)
    assert np.all(np.diff(estimates) < 0)
    np.testing.assert_allclose(estimates, truth, rtol=0.15)


def test_closing_ttc_at_high_frame_rates():
    for fps in (90, 120):
        tracker = ScaleTTC()
        for i in range(fps + 1):
            t = i / fps
            side = 40 / (2 - t)
            ttc = tracker.update((0, 0, side, side), t, 0, True)
            if t >= 0.65:
                assert ttc == pytest.approx(2 - t, rel=0.1)


def test_flow_and_zone():
    rng = np.random.default_rng(4)
    frame = rng.integers(0, 255, (160, 160), dtype=np.uint8)
    box = (35, 35, 120, 120)
    zoom = cv2.warpAffine(frame, cv2.getRotationMatrix2D((80, 80), 0, 1.04), (160, 160))
    assert flow_expands(frame, zoom, box)
    assert not flow_expands(frame, frame, box)
    for angle, flow in [(43, True), (0, False)]:
        f = ScaleTTC()
        assert all(
            f.update((0, 0, 100 + i, 100 + i), i / 30, angle, flow) is None
            for i in range(40)
        )
    assert azimuth(0, 640) == pytest.approx(-50)
    assert azimuth(320, 640) == 0


def gaze(angle, mode="NONE"):
    return {
        "fused_gaze_deg": angle,
        "fallback_mode": mode,
        "adaptive_cone_deg": cone(0, mode),
    }


def test_dwell_cooldown_and_override():
    g = CausalGate()
    step = lambda t, ttc=2, angle=10: g.update(4, t, 10, ttc, gaze(angle))
    first = step(0)
    assert first[0] == "UNSEEN_ALERT" and first[2]["message"] == "Watch Right"
    step(0.1)
    step(0.2)
    assert step(0.249)[0] == "UNSEEN_ALERT"
    assert step(0.25)[0] == "SEEN_SILENT"
    assert step(0.26)[2] is None and g.suppressed == 1
    state, _, cmd = step(0.3, 0.7)
    assert state == "HARD_FLOOR_OVERRIDE" and cmd["urgent"]
    assert step(0.31, 0.65)[2] is None
    assert step(1.6, angle=-30)[0] == "UNSEEN_ALERT"
    assert step(1.81, angle=-30)[2] is not None
    assert cone(1, "NONE") == 12 and cone(0.2, "NONE") == 19
    assert cone(0, "HEAD_YAW_ONLY") == pytest.approx(19.2)


def test_dwell_is_per_track_and_no_face_revokes_silence():
    g = CausalGate()
    for t in (0, 0.1, 0.2, 0.25):
        state, *_ = g.update(1, t, 0, 1, gaze(0))
    assert state == "SEEN_SILENT"
    assert g.update(2, 0.25, 0, 1, gaze(0))[0] == "UNSEEN_ALERT"
    assert g.update(1, 0.26, 0, 1, gaze(None, "NO_FACE_FAILSAFE"))[0] == "UNSEEN_ALERT"
    assert g.update(1, 0.27, 0, 0.9, gaze(0))[0] == "UNSEEN_ALERT"


def test_calibration_perclos_and_mirror_sign():
    a = radians(20)
    assert head_yaw(
        [[cos(a), 0, sin(a)], [0, 1, 0], [-sin(a), 0, cos(a)]]
    ) == pytest.approx(-20)
    e = GazeEstimator(Path("."))
    e.calibrate_center()
    for i in range(16):
        g = e.observe(i / 15, 8, 2, False)
    assert g["calibrated_offset_deg"] == 10 and g["fused_gaze_deg"] == 0
    for i in range(1, 33 * 4):
        g = e.observe(1 + i / 4, 12, None, True)
    assert g["perclos_30s"] == 1 and g["fallback_mode"] == "HEAD_YAW_ONLY"
    assert e.observe(35, None, None, None)["fused_gaze_deg"] is None


def test_blink_revokes_silence_and_repeated_frame_cannot_restore_it():
    gate = CausalGate()
    estimator = GazeEstimator(Path("."))
    for t in (0, 0.4, 0.5, 0.55):
        opened = estimator.observe(t, 0, 0, False)
        state, dwell, _ = gate.update(7, t, 0, 2, opened)
        if t == 0.4:
            assert state == "UNSEEN_ALERT" and dwell == pytest.approx(100.0)
    assert state == "SEEN_SILENT"
    closed = estimator.observe(0.56, 0, None, True)
    assert gate.update(7, 0.56, 0, 2, closed)[:2] == ("UNSEEN_ALERT", 0.0)
    assert gate.update(7, 0.57, 0, 0.7, closed)[0] == "HARD_FLOOR_OVERRIDE"
    assert gate.update(7, 0.58, 0, 2, opened, last_eye_closure=0.56)[:2] == (
        "UNSEEN_ALERT",
        0.0,
    )


def test_scale_only_emergency_on_textureless_target():
    dark = np.zeros((100, 100), np.uint8)
    flow = flow_expands(dark, dark, (10, 10, 90, 90))
    assert flow is None

    def estimates(contact_time, angle, evidence):
        tracker = ScaleTTC()
        values = []
        for i in range(18):
            t = i / 30
            s = 40 / (contact_time - t)
            values.append(tracker.update((0, 0, s, s), t, angle, evidence))
        return [v for v in values if v is not None]

    emergency = estimates(0.98, 0, flow)
    assert emergency and max(emergency) < 0.9
    assert (
        CausalGate().update(1, 0, 0, emergency[0], gaze(0))[0] == "HARD_FLOOR_OVERRIDE"
    )
    assert not estimates(3, 0, flow)
    assert not estimates(0.98, 43, flow)
    assert not estimates(0.98, 0, False)


@pytest.mark.parametrize("scale,expected", [(1.07, True), (1.0, False)])
def test_flow_inner_foreground_over_stationary_asphalt(scale, expected):
    before = np.random.default_rng(52).integers(0, 255, (160, 160), dtype=np.uint8)
    after = before.copy()
    matrix = cv2.getRotationMatrix2D((80, 80), 0, scale)
    warped = cv2.warpAffine(before, matrix, (160, 160))
    after[40:120, 40:120] = warped[40:120, 40:120]
    assert flow_expands(before, after, (25, 25, 135, 135)) is expected


def test_closed_episode_shadow_and_lookaway():
    gate = CausalGate()
    for t in [0, 0.1, 0.2, 0.3]:
        state, _, _ = gate.update(1, t, 0, 2, gaze(0))
    assert state == "SEEN_SILENT"
    assert gate.update(1, 0.4, 0, 2, gaze(40))[0] == "UNSEEN_ALERT"
    gate.update(1, 0.5, 0, 0.7, gaze(0))
    assert gate.update(1, 0.6, 0, None, gaze(0))[0] == "TTC_UNAVAILABLE"
    for t in [0.61, 0.71, 0.81, 0.91, 1.91]:
        gate.update(1, t, 0, 2, gaze(0))
    assert gate.zero == 0
    gate.close(1)
    assert gate.metrics() == {
        "closed_episodes": 2,
        "zero_cue_episodes": 1,
        "ever_attended_episodes": 2,
        "urgent_escalations": 1,
        "baseline_cues": 2,
        "sahaj_cues": 2,
        "cues_avoided": 0,
    }
