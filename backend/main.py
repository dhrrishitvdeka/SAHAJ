import asyncio
import json
import os
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from threading import RLock
from time import monotonic
from typing import Literal
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .engine1_gaze.service import Engine1
from .engine2_fairness.service import Engine2
from .engine3_iccc.service import Engine3
from .runtime import Cabin, Channel
from .schemas import (
    Calibration,
    Engine1FramePayload,
    Engine3FramePayload,
    Junction,
    Playback,
)
from .tier3_loop.world_state import WorldState
from .tier3_loop.zen_router import ZenRouter

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ROOT / "data/clips"
CONFIG = ROOT / "data/configs/junctions.json"
DISPUTES = ROOT / "runtime/disputes"
EngineName = Literal["engine1", "engine2", "engine3"]


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip("'\"")
        if k:
            os.environ.setdefault(k, v)


_MANIFEST_CACHE: dict[Path, tuple[int, int, dict[str, float]]] = {}


def _load_manifest_presets(clips_dir: Path) -> dict[str, float]:
    manifest = clips_dir / "MANIFEST.json"
    try:
        st = manifest.stat()
    except OSError:
        _MANIFEST_CACHE.pop(manifest, None)
        return {}
    cached = _MANIFEST_CACHE.get(manifest)
    if cached and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    presets: dict[str, float] = {}
    for clip in data.get("clips", []):
        name = clip.get("filename")
        if not name:
            continue
        for ev in clip.get("key_events", []):
            ts = ev.get("brake_trigger_s")
            if ts is None and ev.get("label") == "brake_trigger_T_0s":
                ts = ev.get("timestamp_s")
            if isinstance(ts, (int, float)):
                presets[name] = float(ts)
                break
    _MANIFEST_CACHE[manifest] = (st.st_mtime_ns, st.st_size, presets)
    return presets


_load_dotenv(ROOT / ".env")


class BrakeFrame(BaseModel):
    timestamp: float
    decel_g_equiv: float
    waveform: list[dict[str, float]]


class TriggerRequest(BaseModel):
    timestamp: float | None = Field(None, ge=0, allow_inf_nan=False)


class Station:
    def __init__(self):
        self.configs = {
            k: Junction.model_validate(v).model_dump(mode="json", exclude_none=True)
            for k, v in json.loads(CONFIG.read_text()).items()
        }
        self.junction = next(iter(self.configs))
        self.bus = WorldState()
        self.lock = RLock()
        engine1 = Engine1(ROOT / "models")
        self.fairness = Engine2(ROOT / "models", DISPUTES, self.bus)
        self.router = ZenRouter()
        self.route_version = -1
        engine3 = Engine3(ROOT / "models", self.configs[self.junction], self.publish)
        self.channels = {
            "engine1": Channel(engine1, Engine1FramePayload),
            "engine2": Channel(self.fairness, BrakeFrame),
            "engine3": Channel(
                engine3,
                Engine3FramePayload,
                lambda clip: self.bus.reset_clip(self.junction, clip),
            ),
        }
        self.cabin = Cabin(engine1)

    def publish(self, event):
        self.bus.add_pet(self.junction, self.channels["engine3"].clip, event)

    def snapshot(self, name):
        packet = self.channels[name].snapshot()
        if name == "engine2":
            packet.update(self.fairness.progress())
            presets = _load_manifest_presets(CLIPS)
            preset_ts = presets.get(packet.get("clip"))
            dur = packet.get("duration_sec") or 0
            packet["peak_brake_ts"] = (
                preset_ts if preset_ts is not None and dur > preset_ts else None
            )
        if name == "engine1":
            if not packet.get("gaze") or not packet["playing"]:
                packet["gaze"] = self.channels[name].engine.gaze()
            packet["error"] = packet["error"] or self.cabin.error
            if not packet["playing"]:
                packet["audio_cmd"] = []
        return packet

    def tier3(self):
        with self.lock:
            data = self.bus.snapshot()
            if self.route_version != data["version"]:
                self.routes = self.router.routes(data)
                self.route_version = data["version"]
            return data | {"routes": self.routes}

    def close(self):
        self.cabin.close()
        for channel in self.channels.values():
            channel.close()


@asynccontextmanager
async def lifespan(app):
    app.state.station = Station()
    yield
    await asyncio.to_thread(app.state.station.close)


app = FastAPI(title="SAHAJ", lifespan=lifespan)


def clips():
    return sorted(
        p.name
        for p in CLIPS.iterdir()
        if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}
    )


@app.get("/api/clips")
def list_clips():
    return {"clips": clips(), "presets": _load_manifest_presets(CLIPS)}


@app.get("/api/engine3/config")
def junction_config(request: Request, junction: str | None = None):
    s = request.app.state.station
    with s.lock:
        key = junction or s.junction
        if key not in s.configs:
            raise HTTPException(404, "Unknown junction")
        return {"junction": key, "config": s.configs[key], "junctions": list(s.configs)}


@app.post("/api/engine3/homography")
def calibrate_ground(body: Calibration, request: Request):
    s = request.app.state.station
    channel = s.channels["engine3"]
    with s.lock, channel.lock:
        if body.junction != s.junction:
            raise HTTPException(409, "Select this junction before applying anchors")
        config = s.configs[s.junction] | body.model_dump(
            exclude_none=True, exclude={"junction"}, mode="json"
        )
        config["scale_verified"] = (
            False  # Edited landmarks invalidate the independent scale check.
        )
        try:
            channel.engine.configure(config)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        s.configs[s.junction] = config
        channel.clear()
        if channel.source:
            channel.source.control(
                seek=max(
                    0.0,
                    channel.source.latest_frame.time
                    if channel.source.latest_frame
                    else 0.0,
                )
            )
        return {"config": config}


@app.post("/api/{engine}/playback")
def playback(engine: EngineName, body: Playback, request: Request):
    s = request.app.state.station
    channel = s.channels[engine]
    with s.lock, channel.lock:
        selected = body.clip
        if body.junction:
            if engine != "engine3" or body.junction not in s.configs:
                raise HTTPException(422, "Unknown junction for this engine")
            if body.junction != s.junction:
                selected = selected or s.configs[body.junction].get("clip")
        if selected is not None and selected not in clips():
            raise HTTPException(404, "Clip is unavailable in data/clips")
        if engine == "engine2" and selected:
            s.fairness.path = CLIPS / selected
        if body.junction and body.junction != s.junction:
            channel.engine.configure(s.configs[body.junction])
            s.junction = body.junction
            channel.clear()
        try:
            channel.control(
                CLIPS / selected if selected else None, body.playing, body.seek_sec
            )
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return s.snapshot(engine)


@app.post("/api/engine1/calibrate")
def calibrate(request: Request):
    s = request.app.state.station
    if s.cabin.error or not s.cabin.users:
        raise HTTPException(409, s.cabin.error or "Open the cabin feed first")
    s.channels["engine1"].engine.calibrate()
    return {"calibrating": True}


@app.post("/api/engine2/trigger")
def brake(request: Request, body: TriggerRequest | None = None):
    s = request.app.state.station
    channel = s.channels["engine2"]
    with channel.lock:
        ts = body.timestamp if body else None
        if ts is not None:
            if not channel.source:
                raise HTTPException(422, "Timestamp outside the selected clip")
            dur = channel.source.duration
            if dur > 0 and ts >= dur:
                raise HTTPException(422, "Timestamp outside the selected clip")
        try:
            return {"event_id": s.fairness.start(ts)}
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc


@app.get("/api/engine2/dispute/{event_id}/{asset}")
def evidence(
    event_id: UUID, asset: Literal["verify", "clip", "sheet"], request: Request
):
    locker = request.app.state.station.fairness.locker
    if not (locker.root / (event_id.hex + ".json")).is_file():
        raise HTTPException(404, "Unknown receipt")
    if asset == "verify":
        try:
            return locker.verify(event_id.hex)
        except (OSError, ValueError, KeyError):
            return {"valid": False, "receipt_sha256": None}
    ext, mime = (".mp4", "video/mp4") if asset == "clip" else (".jpg", "image/jpeg")
    asset_path = locker.root / (event_id.hex + ext)
    if not asset_path.is_file():
        raise HTTPException(404, "Evidence asset unavailable")
    return FileResponse(asset_path, media_type=mime)


@app.get("/api/tier3/routes")
def routes(request: Request):
    return request.app.state.station.tier3()["routes"]


@app.get("/api/tier3/friction/{token_id}")
def friction(token_id: int, request: Request):
    raw = request.app.state.station.bus.token_wire(token_id)
    if raw is None:
        raise HTTPException(404, "Unknown friction token")
    return Response(content=raw, media_type="application/json")


@app.post("/api/tier3/reset_demo")
def reset_demo(request: Request):
    s = request.app.state.station
    with (
        s.lock,
        s.channels["engine1"].lock,
        s.channels["engine2"].lock,
        s.channels["engine3"].lock,
    ):
        for name in ("engine1", "engine2", "engine3"):
            channel = s.channels[name]
            if channel.source:
                channel.source.control(False, 0)
            channel.clear()
        s.channels["engine1"].engine.reset_session()
        s.bus.reset_demo()
        s.fairness.reset_demo()
    return {"version": s.bus.rev}


@app.get("/api/engine3/conflict/{event_id}")
def conflict(event_id: str, request: Request):
    channel = request.app.state.station.channels["engine3"]
    with channel.lock:
        evidence = channel.engine.replay(event_id)
    if evidence is None:
        raise HTTPException(404, "Conflict evidence expired")
    return evidence


@app.get("/api/{engine}/{feed}")
async def video(engine: EngineName, feed: str, request: Request):
    valid = {
        "engine1": {"road_feed", "cabin_feed"},
        "engine2": {"feed"},
        "engine3": {"cctv_feed"},
    }
    if feed not in valid[engine]:
        raise HTTPException(404, "Unknown feed")
    s = request.app.state.station
    cabin = feed == "cabin_feed"
    source = s.cabin if cabin else s.channels[engine]

    async def frames():
        acquired_cabin = False
        acquired_viewer = False
        channel = s.channels[engine]
        last = None
        try:
            if cabin:
                await asyncio.to_thread(s.cabin.acquire)
                acquired_cabin = True
            await asyncio.to_thread(channel.viewer, 1)
            acquired_viewer = True
            while not await request.is_disconnected():
                data = source.image
                if data is not None and data is not last:
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(data)).encode()
                        + b"\r\n\r\n"
                        + data
                        + b"\r\n"
                    )
                    last = data
                await asyncio.sleep(0.02)
        finally:
            if acquired_viewer:
                await asyncio.shield(asyncio.to_thread(channel.viewer, -1))
            if acquired_cabin:
                await asyncio.shield(asyncio.to_thread(s.cabin.release))

    return StreamingResponse(
        frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.websocket("/ws/{stream}")
async def socket(ws: WebSocket, stream: str):
    await ws.accept()
    if stream not in {"engine1", "engine2", "engine3", "tier3"}:
        await ws.close(code=1008)
        return
    s = ws.app.state.station
    disconnect = asyncio.create_task(ws.receive())
    previous = None
    connected_at = monotonic()
    channel = s.channels.get(stream)
    if channel:
        await asyncio.to_thread(channel.viewer, 1)
    last_command = -1
    try:
        while not disconnect.done():
            if stream == "tier3":
                data = await asyncio.to_thread(s.tier3)
                if data["version"] == 0 and ws.query_params.get("v") != "2":
                    data = {
                        k: data[k] for k in ("version", "hotspots", "friction_tokens")
                    }
            else:
                data = s.snapshot(stream)
            if stream == "engine1":
                cutoff = max(connected_at, monotonic() - 0.5)
                data["audio_cmd"] = [
                    cmd
                    for at, cmd in s.channels[stream].recent_audio
                    if at >= cutoff
                    and cmd["event_id"] > last_command
                    and data["playing"]
                ]
                if data["audio_cmd"]:
                    last_command = data["audio_cmd"][-1]["event_id"]
            if data != previous:
                await ws.send_json(data)
                previous = data
            await asyncio.sleep(0.025 if stream != "tier3" else 0.15)
    except (WebSocketDisconnect, OSError):
        pass
    finally:
        disconnect.cancel()
        with suppress(BaseException):
            await disconnect
        if channel:
            await asyncio.shield(asyncio.to_thread(channel.viewer, -1))
