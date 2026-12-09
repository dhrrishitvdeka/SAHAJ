import asyncio
import json
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import cv2
import numpy as np
import pytest
from brake_fixtures import road_frame, write_brake
from pydantic import ValidationError

from backend.engine2_fairness.causal_vlm import CausalVLM
from backend.engine2_fairness.contact_sheet import contact_sheet
from backend.engine2_fairness.dispute_locker import DisputeLocker, canonical
from backend.engine2_fairness.friction import FrictionToken
from backend.engine2_fairness.jerk_trigger import JerkTrigger
from backend.engine2_fairness.ring_buffer import RingBuffer, Sample
from backend.engine2_fairness.service import Engine2, evidence_window
from backend.tier3_loop.world_state import WorldState
from backend.tier3_loop.zen_router import DEMO_BRAKE, ZenRouter


def sheet(defensive=True):
    return contact_sheet([Sample(t, road_frame(t, defensive), {}) for t in (1, 2, 3)])


def facts(defensive=True):
    return {
        "peak_decel_g": 0.54,
        "sustained_short_lead": not defensive,
        "gaze_on_road_pct_last_2s": 95 if defensive else 30,
        "new_lateral_track_entered_corridor": False,
        "lead_vehicle_ttc_t_minus_2s": None if defensive else 0.8,
    }


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for key in ("GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)


def test_ring_and_contact_sheet(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ring = RingBuffer()
    for i in range(130):
        ring.append(i / 30, road_frame(i / 30), {"index": i})
    assert (
        len(ring.dump_window()) == 90 and ring.dump_window()[0].telemetry["index"] == 40
    )
    chosen = ring.extract_keyframes(4)
    assert [s.ts for s in chosen] == [2, 3, 4]
    image = cv2.imdecode(
        np.frombuffer(contact_sheet(chosen), np.uint8), cv2.IMREAD_COLOR
    )
    assert image.shape == (360, 1536, 3)
    for i, s in enumerate(chosen):
        panel = image[40:, 512 * i : 512 * (i + 1)]
        assert np.mean(cv2.absdiff(panel, cv2.resize(s.frame, (512, 320)))) < 3
    assert not list(tmp_path.iterdir())


def test_lock_window_tamper_and_canonical_hash(tmp_path):
    import hashlib

    path = tmp_path / "road.mp4"
    write_brake(path, True)
    samples = evidence_window(path, 3, ())
    assert samples[0].ts == 0.5 and samples[-1].ts == pytest.approx(3.5 - 1 / 30)
    jpeg = sheet()
    v = CausalVLM().classify(jpeg, facts()).model_dump()
    locker = DisputeLocker(tmp_path / "disputes")
    eid = uuid4().hex
    m = locker.save(eid, [s.frame for s in samples], jpeg, facts(), v)
    clip = locker.root / (eid + ".mp4")
    cap = cv2.VideoCapture(str(clip))
    assert cap.read()[0] and cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(
        cv2.CAP_PROP_FPS
    ) == pytest.approx(3.0)
    cap.release()
    assert (
        m["receipt_sha256"]
        == hashlib.sha256(
            clip.read_bytes() + canonical(facts()) + canonical(v)
        ).hexdigest()
    )
    assert locker.verify(eid)["valid"]
    with clip.open("r+b") as f:
        f.seek(-1, 2)
        last = f.read(1)
        f.seek(-1, 2)
        f.write(bytes([last[0] ^ 1]))
    assert not locker.verify(eid)["valid"]


@pytest.mark.parametrize("defensive", [True, False])
def test_offline_verdict(defensive):
    jpeg = sheet(defensive)
    t = perf_counter()
    v = CausalVLM().classify(jpeg, facts(defensive))
    elapsed = (perf_counter() - t) * 1000
    assert elapsed < 100 and v.latency_ms < 100
    assert v.inference_mode == "OFFLINE_FALLBACK"
    assert (v.verdict == "DEFENSIVE_EVASION") == defensive
    assert (v.defensive_skill_delta > 0) == defensive


def test_token_size_pii_and_ledger_routes_reset():
    b = WorldState()
    router = ZenRouter()
    before = router.routes(b.snapshot())
    tok = FrictionToken.make(DEMO_BRAKE, "crater_pothole_evasion", 0.54, 1796985601)
    raw = tok.wire()
    assert len(raw) <= 500 and json.loads(raw)["ts5m"] % 300 == 0
    with pytest.raises(ValidationError):
        FrictionToken.model_validate(json.loads(raw) | {"driver_name": "test"})
    v = CausalVLM().classify(sheet(), facts())
    row = b.complete_event(b.generation, "abc", "a" * 64, v, tok)
    assert raw == row["raw_json"].encode() and row["payload_bytes"] == len(raw)
    pet = {
        "track_ids": [1, 2],
        "classes": ["car", "person"],
        "timestamp": 1.0,
        "x_m": 1,
        "y_m": 2,
        "pet_sec": 0.8,
        "delta_psi_deg": 90,
        "lat": 19.1135,
        "lng": 72.9037,
    }
    for junction in ("junction_a", "other"):
        b.add_pet(junction, "x.mp4", pet)
    after = router.routes(b.snapshot())
    assert (
        after["fastest_route"]["stress_score"] > before["fastest_route"]["stress_score"]
    )
    assert set(after["fastest_route"]["hazards"]) == {"F1", "P2", "P3"}
    assert after["zen_route"]["stress_score"] < after["fastest_route"]["stress_score"]
    assert after["zen_route"]["nodes"] != before["zen_route"]["nodes"]
    b.reset_clip("junction_a", "x.mp4")
    state = b.snapshot()
    assert [h["junction"] for h in state["hotspots"]] == ["other"]
    assert (
        len(state["phyd_ledger"]) == len(state["friction_tokens"]) == 1
        and state["skill_score"] == 65
    )
    generation = b.generation
    b.reset_demo()
    assert b.complete_event(generation, "old", "a" * 64, v, tok) is None
    assert not b.snapshot()["phyd_ledger"]


def test_optical_flow_threshold_and_refractory():
    rng = np.random.default_rng(5)
    texture = rng.integers(0, 255, (180, 320), np.uint8)
    detector = JerkTrigger()
    fires = []
    for i in range(160):
        # Repeated sharp upward pitch, interspersed with quiet frames.
        dy = 0 if i % 10 < 5 else -5
        shifted = cv2.warpAffine(
            texture, np.float32([[1, 0, 0], [0, 1, dy]]), (320, 180)
        )
        g, fire = detector.update(cv2.cvtColor(shifted, cv2.COLOR_GRAY2BGR), i / 30)
        if fire:
            assert g >= 0.4
            fires.append(i / 30)
    assert len(fires) == 2 and fires[1] - fires[0] >= 4


def test_sustained_brake_fires_once_until_rearmed(monkeypatch):
    frame = np.zeros((180, 320, 3), np.uint8)
    flow = np.zeros((180, 320, 2), np.float32)
    monkeypatch.setattr(cv2, "calcOpticalFlowFarneback", lambda *args: flow)
    detector = JerkTrigger(smooth_window=5)
    flow[12:75, :, 1] = -5
    fires = [detector.update(frame, i / 30)[1] for i in range(161)]
    assert sum(fires) == 1 and fires[1]

    flow.fill(0)
    for i in range(161, 171):
        value, fire = detector.update(frame, i / 30)
        assert not fire
    assert value < 0.40
    flow[12:75, :, 1] = -5
    assert sum(detector.update(frame, i / 30)[1] for i in range(171, 181)) == 1


def test_central_dog_does_not_supply_lead_vehicle_ttc(tmp_path):
    engine = Engine2(tmp_path, tmp_path, WorldState(), None)
    dog = {
        "track_id": 1,
        "cls": "dog",
        "azimuth_deg": 0,
        "bbox": (290, 200, 350, 280),
        "ttc_sec": 1.2,
    }
    engine.road = Mock()
    engine.road.road.return_value = (None, {"tracks": [dog]})
    frame = road_frame(0, False)
    samples = [Sample(i / 30, frame, {"g": 0.03}) for i in range(76)]
    try:
        telemetry = engine.facts(samples, samples, 2.5)
        assert telemetry["peak_decel_g"] == 0.03
        assert telemetry["animal_present"] is True
        assert telemetry["lead_vehicle_ttc_t_minus_2s"] is None
        verdict = engine.vlm.classify(sheet(False), telemetry)
        assert verdict.verdict == "DEFENSIVE_EVASION"
        assert verdict.root_cause == "animal_present"
    finally:
        engine.close()


def test_explicit_trigger_immediately_after_seek(tmp_path):
    engine = Engine2(tmp_path, tmp_path / "locked", WorldState(), None)
    engine.path = tmp_path / "road.mp4"
    write_brake(engine.path, False)
    engine.road = Mock()
    engine.road.road.return_value = (None, {"tracks": []})
    try:
        engine.frame(road_frame(1, False), 1.0)
        engine.reset()  # A seek clears the buffer before the next decoded frame.
        with pytest.raises(ValueError, match="Play a clip before triggering"):
            engine.start()
        event_id = engine.start(3.0)
        engine.job.result(timeout=30)
        assert engine.problem is None
        assert engine.latest["event_id"] == event_id
        telemetry = engine.latest["telemetry"]
        assert telemetry["trigger_ts_s"] == 3.0
        assert telemetry["trigger_provenance"] == "manual_reconstructed"
        assert engine.locker.verify(event_id)["valid"]
    finally:
        engine.close()


def test_provider_wall_clock_timeout(monkeypatch):
    async def stalled(*args):
        await asyncio.sleep(20)

    monkeypatch.setattr(CausalVLM, "_live", stalled)
    monkeypatch.setenv("OPENAI_API_KEY", "local-test-only")
    start = perf_counter()
    verdict = CausalVLM().classify(sheet(), facts())
    assert 3.4 <= perf_counter() - start < 4.5
    assert verdict.inference_mode == "OFFLINE_FALLBACK"


def test_bus_accepts_validated_wire_and_rejects_extra_fields():
    bus = WorldState()
    token = FrictionToken.make(DEMO_BRAKE, "sudden_cut_in", 0.7, 1796985601)
    bus.add_friction("engine2", token.wire())
    assert bus.token_wire(1) == token.wire()
    assert ZenRouter().routes(bus.snapshot())["fastest_route"]["hazards"] == ["F1"]
    with pytest.raises(ValidationError):
        bus.add_friction(
            "engine2", canonical(json.loads(token.wire()) | {"reg": "ABC"})
        )
    assert len(bus.snapshot()["friction_tokens"]) == 1


@pytest.mark.parametrize("provider", ["OPENAI", "GEMINI"])
def test_provider_request_and_invalid_reply(monkeypatch, provider):
    import httpx

    jpeg = sheet()
    good = (
        CausalVLM()
        .classify(jpeg, facts())
        .model_dump(exclude={"latency_ms", "inference_mode"})
    )
    supplied = [json.dumps(good), '{"driver_fault_score":99}']

    async def post(self, url, json, headers):
        import base64

        assert base64.b64encode(jpeg).decode() in str(json)
        assert "lead_vehicle_ttc_t_minus_2s" in str(json)
        assert "additionalProperties" in str(json)
        raw = supplied.pop(0)
        data = (
            {"choices": [{"message": {"content": raw}}]}
            if provider == "OPENAI"
            else {"candidates": [{"content": {"parts": [{"text": raw}]}}]}
        )
        return httpx.Response(200, json=data, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setenv(provider + "_API_KEY", "local-test-only")
    assert CausalVLM().classify(jpeg, facts()).inference_mode == "LIVE_VLM"
    assert CausalVLM().classify(jpeg, facts()).inference_mode == "OFFLINE_FALLBACK"


def test_abstention_with_unpaired_gaze_and_live_accusation(monkeypatch):
    from backend.engine2_fairness.causal_vlm import Decision

    jpeg = cv2.imencode(".jpg", np.full((360, 1536, 3), 120, np.uint8))[1].tobytes()
    f = facts(False) | {
        "sustained_short_lead": False,
        "lead_vehicle_ttc_t_minus_2s": None,
        "gaze_on_road_pct_last_2s": None,
    }
    client = CausalVLM()
    assert client.classify(jpeg, f).verdict == "INSUFFICIENT_EVIDENCE"
    assert (
        client.classify(jpeg, f | {"sustained_short_lead": True}).verdict
        == "AVOIDABLE_RISK"
    )

    async def accuse(*args):
        return Decision(
            verdict="AVOIDABLE_RISK",
            root_cause="open_sightline_tailgating",
            driver_fault_score=0.9,
            defensive_skill_delta=-5,
            evidence_summary="Claim",
            coaching_note="Review",
            confidence=0.9,
        )

    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setattr(client, "_live", accuse)
    v = client.classify(jpeg, f)
    assert (v.verdict, v.driver_fault_score, v.defensive_skill_delta) == (
        "INSUFFICIENT_EVIDENCE",
        0,
        0,
    )


def test_credit_replay_uses_original_timestamp():
    b = WorldState()
    v = CausalVLM().classify(sheet(), facts())
    token = FrictionToken.make(DEMO_BRAKE, v.root_cause, 0.5, 1700000000)
    for idx, t in enumerate([7, 7, 6.5, 7.5, 10, 10.01]):
        item = b.complete_event(0, str(idx), "a" * 64, v, token, "recording", t)
        if idx in [1, 2, 3, 4]:
            assert item == {"duplicate_of": "0"}
    state = b.snapshot()
    assert len(state["friction_tokens"]) == len(state["phyd_ledger"]) == 2
    assert state["skill_score"] == 80


def test_hotspot_aggregation():
    router = ZenRouter()
    h = {"pet_sec": 0.8, "junction": "junction_a", "id": 1}
    r = router.routes({"friction_tokens": [], "hotspots": [h] * 55})
    (marker,) = r["markers"]
    assert marker["penalty"] == 28 and "55 playback-s" in marker["label"]
    assert "simulated" in marker["location_source"]


def test_receipt_original_waveform(tmp_path):
    e = Engine2(tmp_path, tmp_path, WorldState(), lambda: None)
    e.road = SimpleNamespace(
        reset=lambda: None, close=lambda: None, road=lambda *a: (None, {"tracks": []})
    )
    try:
        for i in range(45):
            e.frame(road_frame(i / 30), i / 30)
        buf = e.ring.dump_window()
        f = e.facts(buf, buf, 44 / 30)
        assert f["original_waveform"] and f["peak_decel_g"] == max(
            p["g"] for p in e.wave if p["t"] >= 44 / 30 - 0.5
        )
    finally:
        e.close()


@pytest.mark.parametrize(
    "manual,buffered,provenance",
    [
        (False, True, "optical_flow_auto"),
        (True, True, "manual_live"),
        (True, False, "manual_reconstructed"),
        (True, "sparse", "manual_reconstructed"),
        (True, "continuous", "manual_live"),
        (True, "gap", "manual_reconstructed"),
    ],
)
def test_signed_trigger_provenance(tmp_path, manual, buffered, provenance):
    path = tmp_path / "drive.mp4"
    write_brake(path, False)
    engine = Engine2(tmp_path, tmp_path / "locked", WorldState(), lambda: None)
    engine.road = SimpleNamespace(
        reset=lambda: None,
        close=lambda: None,
        road=lambda *args: (None, {"tracks": []}),
    )
    buf = (
        [
            Sample(
                i / 30, road_frame(i / 30, False), {"g": i / 100, "gaze_on_road": True}
            )
            for i in range(91)
        ]
        if buffered
        else []
    )
    try:
        trigger = 3.0
        if isinstance(buffered, str):
            trigger = 2.5
            if buffered == "continuous":
                buf = buf[60:76]
            elif buffered == "gap":
                buf = [buf[60], buf[75]]
            else:
                buf = [buf[0], buf[75]]
        engine._process("sample", path, trigger, buf, manual, 0)
        assert engine.problem is None
        telemetry = engine.latest["telemetry"]
        assert telemetry["trigger_provenance"] == provenance
        assert telemetry["gaze_on_road_pct_last_2s"] is None
        assert engine.locker.verify("sample")["valid"]
        assert telemetry["original_waveform"] == (
            buffered is True or buffered == "continuous"
        )
        if buffered is True:
            assert telemetry["peak_decel_g"] == 0.90
    finally:
        engine.close()


@pytest.mark.parametrize("live", [False, True])
def test_stationary_animal_review_emits_no_token(tmp_path, monkeypatch, live):
    from unittest.mock import AsyncMock

    from backend.engine2_fairness import service
    from backend.engine2_fairness.causal_vlm import fallback

    bus = WorldState()
    engine = service.Engine2(tmp_path, tmp_path / "locked", bus, None)
    gray = np.full((360, 640, 3), 127, np.uint8)
    samples = [Sample(i / 30, gray, {}) for i in range(90)]
    f = facts() | {
        "peak_decel_g": 0.0,
        "animal_present": True,
        "animal_crossed": False,
        "original_waveform": True,
    }
    monkeypatch.setattr(service, "evidence_window", lambda *args: samples)
    monkeypatch.setattr(engine, "facts", lambda *args: f)
    if live:
        monkeypatch.setenv("OPENAI_API_KEY", "test")
        monkeypatch.setattr(
            engine.vlm, "_live", AsyncMock(return_value=fallback(sheet(), facts()))
        )
    path = tmp_path / "source"
    path.write_bytes(b"gray")
    try:
        engine._process("sample", path, 2.5, samples, True, bus.generation)
        assert engine.problem is None
        v = engine.latest["verdict"]
        assert v["verdict"] == "INSUFFICIENT_EVIDENCE"
        assert v["defensive_skill_delta"] == v["driver_fault_score"] == 0
        assert "animal" in v["evidence_summary"].lower()
        assert bus.snapshot()["friction_tokens"] == []
    finally:
        engine.close()
