import numpy as np
import pytest

from backend.engine3_iccc.homography import contact, homography, project
from backend.engine3_iccc.max_pressure import pressures
from backend.engine3_iccc.pet_engine import PETEngine, cell_crossings
from backend.engine3_iccc.virtual_lanes import cluster_lanes


def test_contact_projection():
    src = [(120, 50), (460, 70), (600, 420), (10, 380)]
    known = np.array([[0.08, 0.004, -10], [0.001, -0.05, 25], [0.0003, 0.001, 1]])
    dest = [project(known, p) for p in src]
    h = homography(src, dest)
    for box in [(85, 70, 155, 210), (301, 81, 399, 265)]:
        pt = ((box[0] + box[2]) / 2, box[3])
        assert (
            np.linalg.norm(np.array(project(h, contact(box))) - project(known, pt))
            < 0.05
        )
    with pytest.raises(ValueError):
        homography(src[:3] + [src[2]], dest)


def test_directed_lane_separation():
    paths = []
    for base, reverse in [(0, False), (4, False), (0, True)]:
        for jitter in [-0.2, 0, 0.2]:
            x = np.linspace(0, 12, 20)
            path = np.column_stack((x, np.full_like(x, base + jitter)))
            paths.append(path[::-1] if reverse else path)
    lanes = cluster_lanes(paths)
    assert len(lanes) == 3
    summary = {
        (round(l["points"][7][1]), l["points"][0][0] < l["points"][-1][0])
        for l in lanes
    }
    assert summary == {(0, True), (4, True), (0, False)}
    for lane in lanes:
        assert len(lane["points"]) == 15
        assert lane["half_width_m"] == pytest.approx(0.5 + np.std([-0.2, 0, 0.2]))


def agent(i, x, heading, cls="car"):
    return {"track_id": i, "cls": cls, "x_m": x, "y_m": 0.5, "heading_deg": heading}


@pytest.mark.parametrize(
    "heading,gap,cls,expected",
    [
        (5, 0.8, "car", 0),
        (70, 1.1, "car", 1),
        (3, 1.2, "bicycle", 1),
        (0, 1.2, "person", 1),
        (90, 1.5, "car", 0),
        (90, 0.02, "car", 0),
        (25, 0.8, "car", 0),
    ],
)
def test_pet(heading, gap, cls, expected):
    p = PETEngine()
    p.update([agent(1, -0.1, 0)], -0.1)
    p.update([agent(1, 0.1, 0)], 0)
    p.update([agent(1, 1.0, 0)], 0.2)
    p.update([agent(2, -0.1, heading, cls)], 0.19 + gap)
    assert not p.update([agent(2, 0, heading, cls)], 0.2 + gap)
    events = p.update([agent(2, 1.0, heading, cls)], 0.3 + gap)
    assert len(events) == expected
    if expected:
        assert events[0]["pet_sec"] == pytest.approx(gap)
        assert not p.update([agent(2, 1.3, heading, cls)], 0.3 + gap)


def test_spillback_area_weighted_pressure():
    config = {
        "approaches": {"a": [(0, 0), (8, 0), (8, 1), (0, 1)]},
        "exits": {"e": [(10, 0), (18, 0), (18, 1), (10, 1)]},
        "phases": [{"id": "north", "upstream": "a", "downstream": "e"}],
    }
    car = {
        "x_m": 12.0,
        "y_m": 0.5,
        "cls": "car",
        "footprint_l_m": 4.0,
        "footprint_w_m": 1.7,
    }
    phase = pressures(config, [car])[0]
    loaded = pressures(
        config, [car, car | {"x_m": 2.0, "footprint_l_m": 7.6, "footprint_w_m": 1.0}]
    )[0]
    assert loaded["upstream_occ"] == pytest.approx(0.95)
    assert loaded["downstream_occ"] == pytest.approx(0.85)
    assert loaded["spillback_active"] and loaded["pressure"] == 0.0
    assert phase["downstream_occ"] == pytest.approx(0.85)
    assert phase["pressure"] == 0 and phase["spillback_active"]
    assert pressures(config, [car | {"x_m": 2}])[0]["pressure"] == pytest.approx(0.85)


def test_fast_tracks_cross_unsampled_pet_cell():
    p = PETEngine()
    p.update([agent(1, 0.75, 0)], 0)
    p.update([agent(1, 2.25, 0)], 0.1)
    p.update([agent(2, 1.5, 90) | {"y_m": -0.25}], 0.8)
    (event,) = p.update([agent(2, 1.5, 90) | {"y_m": 1.25}], 0.9)
    assert event["timestamp"] == pytest.approx(0.8 + 0.1 / 6)
    assert event["pet_sec"] == pytest.approx(0.8 + 0.1 / 6 - 0.1 * 5 / 6)
    assert (event["x_m"], event["y_m"]) == pytest.approx((1.5, 0))
    assert list(cell_crossings((1.5, 1.5), (-0.5, -0.5))) == [
        (0.25, (0, 0)),
        (0.75, (-1, -1)),
    ]


def test_unobserved_visit_does_not_promote():
    p = PETEngine()
    p.update([agent(1, 0.5, 0)], 0)
    p.update([], 0.1)
    assert not p.update([agent(2, 0.5, 90)], 0.4)
    assert not p.update([agent(2, 1.1, 90)], 0.5)
    assert p.unverified_candidates == 1


def test_boundary_vehicle_assigned_once():
    a = [(0, 0), (2, 0), (2, 2), (0, 2)]
    b = [(x + 2, y) for x, y in a]
    config = {
        "approaches": {"a": a},
        "exits": {"b": b},
        "phases": [{"id": "x", "upstream": "a", "downstream": "b"}],
    }
    v = {
        "x_m": 2.0,
        "y_m": 1.0,
        "footprint_l_m": 1.0,
        "footprint_w_m": 1.0,
        "cls": "car",
    }
    r = pressures(config, [v])[0]
    assert (r["upstream_occ"], r["downstream_occ"]) == (0.25, 0.0)


@pytest.mark.parametrize("matched_speed,expected", [(True, 0), (False, 1)])
def test_rider_association_requires_motion_and_proximity(matched_speed, expected):
    p = PETEngine()
    events = []
    for i in range(18):
        x = -0.7 + i * 0.2
        tracks = [
            agent(1, x, 0, "motorcycle") | {"speed_mps": 2.0},
            agent(2, x - 1.2, 0, "person")
            | {"speed_mps": 2.0 if matched_speed else 0.5},
        ]
        events.extend(p.update(tracks, i * 0.1))
    assert len(events) == expected


def test_rider_bbox_overlap_suppresses_self_collision():
    p = PETEngine()
    events = []
    for i in range(18):
        x = -0.7 + i * 0.2
        px = 100 + i * 10
        tracks = [
            agent(1, x, 0, "motorcycle")
            | {"speed_mps": 2.0, "bbox": (px, 220, px + 60, 290)},
            # Ground projection offset 1.8m (> 1.3m metric gate) from elevated footpegs
            agent(2, x - 1.8, 0, "person")
            | {"speed_mps": 1.6, "bbox": (px + 10, 180, px + 48, 275)},
        ]
        events.extend(p.update(tracks, i * 0.1))
    assert events == []


def test_engine3_heading_30fps_window_and_roi_union(tmp_path):
    from backend.engine3_iccc.service import Engine3

    corners = [[0, 0], [10, 0], [10, 10], [0, 10]]
    config = {
        "image_size": [100, 100],
        "image_points": [[0, 0], [100, 0], [100, 100], [0, 100]],
        "ground_points": corners,
        "approaches": {"far_north": [[2, 10], [8, 10], [8, 16], [2, 16]]},
        "exits": {},
        "phases": [],
    }
    engine = Engine3(tmp_path, config, lambda ev: None)
    assert engine.roi_bounds == (-2.5, 14.0, -4.5, 16.0)

    # Slow vehicle moving 1.5 m/s along +y at 30 fps (0.05m/frame; 0.2m in 5 frames < 0.5m)
    seq = []
    for i in range(15):
        y_px = 10.0 + i * 0.5  # 0.05 m/frame
        seq.append([(1, "car", (45.0, y_px - 4.0, 55.0, y_px))])
    seq.append([])  # 1-frame occlusion drop
    seq.append([(1, "car", (45.0, 14.0, 55.0, 18.0))])

    class Stub:
        def detect(self, frame):
            return seq.pop(0)

    engine.tracker = Stub()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    try:
        for i in range(17):
            _, data = engine.frame(frame, i / 30.0)
        assert 1 in engine.headings
        assert data["tracks"][0]["heading_deg"] == pytest.approx(90.0, abs=1.0)
    finally:
        engine.close()
