import asyncio
import json
from time import perf_counter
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
from backend.engine2_fairness.service import evidence_window
from backend.tier3_loop.world_state import WorldState
from backend.tier3_loop.zen_router import DEMO_BRAKE, ZenRouter


def sheet(defensive=True):
    return contact_sheet([Sample(t, road_frame(t, defensive), {}) for t in (1, 2, 3)])


def facts(defensive=True):
    return {
        "peak_decel_g": 0.54,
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
