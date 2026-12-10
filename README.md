# SAHAJ

**Spatial-Attention & Hazard-Aware Joint Vision** is a local Windows road-safety console built with FastAPI, OpenCV, YOLO11n, ByteTrack, MediaPipe, and React. It links in-cabin driver attention, brake-event causal fairness, junction conflict radar, and corridor-level route stress on a shared event bus.

## Console Overview

| Stage | Engine | Example Clip (`data/clips/`) | What It Does |
| --- | --- | --- | --- |
| **01 · Driver attention** | Engine 1 | `clip1_gaze_hazards.mp4` | Pairs road-hazard bearings and TTC with live cabin gaze to suppress redundant alerts and play stereo directional cues. |
| **02 · Causal fairness** | Engine 2 | `clip2_defensive_brake.mp4`, `clip3_avoidable_risk.mp4` | Buffers 3 s of dashcam frames, builds a 3-panel contact sheet around brake triggers, locks SHA-256 dispute receipts, and emits anonymous friction tokens. |
| **03 · Junction radar** | Engine 3 | `clip4_junction_a.mp4` | Projects single-camera CCTV onto a 2D metric ground plane, clusters virtual lanes, flags near-miss PET crossings, and computes phase pressure. |
| **04 · Zen map & PHYD** | Tier 3 Bus | Shared live state | Combines friction tokens and junction hotspots to compare Fastest vs. Zen routes (Powai to BKC) and update a simulated PHYD skill ledger. |

---

## Quick Start (Windows)

Use **64-bit Python 3.11** (required for the pinned `mediapipe==0.10.21` wheel) and **Node.js 22.12+** with `npm`. Inference runs on CPU.

### 1. Set up Python environment & model weights

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/download_models.py
```

`download_models.py` downloads `yolo11n.pt` and `face_landmarker.task` into `models/` and verifies both against SHA-256 checksums.

### 2. Add video clips

Place your `.mp4` / `.avi` / `.mov` / `.mkv` recordings (and optional `MANIFEST.json`) inside `data/clips/`. The clip list in the UI refreshes automatically while the console is open.

### 3. Install & build the frontend

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run build
Set-Location ..
```

### 4. Run the console

Start the FastAPI backend in one PowerShell terminal (keep a single Uvicorn worker so camera capture, trackers, and the in-memory bus share one owner):

```powershell
.\.venv\Scripts\uvicorn.exe backend.main:app --reload
```

Start the Vite frontend in a second terminal and open `http://localhost:5173`:

```powershell
Set-Location frontend
npm.cmd run dev
```

Vite proxies `/api` and `/ws` to `http://127.0.0.1:8000`. To enable live VLM brake reviews in Engine 2, copy `.env.example` to `.env`, set `GEMINI_API_KEY` or `OPENAI_API_KEY` (Gemini takes precedence), and start Uvicorn with `--env-file .env`.

---

## How Each Stage Works

### 01 · Driver Attention (Engine 1)

1. Open **01 Driver attention**, select a dashcam clip, and allow desktop webcam access for cabin gaze (`OpenCV` tries DirectShow first, then the default backend).
2. Look straight ahead and click **Zero-center calibrate (1s)** while holding steady. The cabin preview is mirrored for comfort, while gaze angles use unmirrored coordinates (`road-left < 0°`).
3. Click **Enable stereo audio** to unlock Web Audio stereo panning for spoken warnings and audio pings.

**Under the hood:**
- Road objects are tracked with YOLO11n + ByteTrack (with aliases for `auto_rickshaw`). Time-to-collision (TTC) fits inverse bounding-box scale, smooths derivative estimates (`0.25` update gain), and cross-checks expansion against optical flow.
- Missing faces, stale samples, or bilateral blinks (`> 0.55`) revoke alert suppression; unreliable iris geometry falls back to head yaw with a narrower attention cone.
- Attended threats accumulate at most `100 ms` per frame interval toward a `250 ms` suppression threshold. Critical threats below `0.9 s` TTC trigger a hard-floor override even during normal cooldown (`1.5 s`).

---

### 02 · Causal Fairness (Engine 2)

1. Open **02 Causal fairness** and select **Defensive evasion** (`clip2_defensive_brake.mp4`) or **Open highway brake (abstention)** (`clip3_avoidable_risk.mp4`).
2. Wait for the clip to buffer or click **Jump & Trigger Peak Brake** / **Trigger harsh brake** at any timestamp (including while paused).

**Under the hood:**
- Playback keeps up to `90` timestamped `640×360` BGR frames in RAM (`~59.3 MiB`) and computes a dimensionless visual brake proxy from upper-band pitch flow and radial road-plane expansion (auto-trigger threshold `0.40` with a `4 s` clip-time cooldown).
- On trigger at time `T`, Engine 2 builds `90` output frames (`30 fps`, starting at `T - 2.5 s`) and a 3-panel contact sheet (`T - 2 s`, `T - 1 s`, `T - 0 s`). Presenter webcam observations are excluded from prerecorded driver scoring.
- Without API credentials (or if a live VLM call exceeds its `3.5 s` deadline), Engine 2 falls back to deterministic telemetry rules requiring at least `0.020` visual brake proxy and lateral hazard/approach evidence; insufficient evidence yields a neutral review with zero fault and zero score change.
- Evidence is saved to `runtime/disputes/` as an H.264/MP4V clip, contact sheet JPEG, and JSON telemetry locked by a SHA-256 digest over the MP4 bytes and sorted compact JSON payloads. **Verify SHA-256 receipt** re-reads disk files and verifies integrity.

---

### 03 · Junction Radar (Engine 3)

1. Open **03 Junction radar** and select `clip4_junction_a.mp4` (auto-selected when available).
2. Click **Edit four anchors** to drag corner handles on the CCTV feed or edit coordinates directly, then click **Apply homography** for the running session (save edits to `data/configs/junctions.json` to persist across restarts).

**Camera Geometry & Single-Camera Scope:**
- Engine 3 uses **one fixed tilted CCTV camera per junction** (`data/configs/junctions.json`) projected onto a 2D metric ground plane via a 4-point Hartley-normalized planar homography (`backend/engine3_iccc/homography.py`).
- Multi-angle camera fusion is not used in the current pipeline: each entry in `junctions.json` maps a single camera view to its ground plane. A single-camera setup is fast and easy to calibrate on CPU, though far-field perspective compression and tall-vehicle occlusions would require synchronized multi-camera calibration to resolve.
- The bundled `junction_a` calibration (`1280×720` image to a nominal `12 × 10` ground rectangle) is an unverified example geometry; when `scale_verified` or `timing_verified` is `false`, outputs are labeled as playback-relative candidates.

**Sequential CPU-Safe Frame Stepping & Two-Wheeler/Pedestrian Tracking:**
- Prerecorded clips in Engine 3 use `SequentialVideoSource` (`backend/runtime.py`), which decodes every frame sequentially using exact video timestamps (`frame_idx / source_fps`) at the CPU's natural inference pace instead of dropping frames to match wall-clock `30 fps`.
- Engine 3 runs YOLO11n at `imgsz = 640` and `conf = 0.22` with per-class ByteTrack (`backend/tracking.py`) and calibrated post-threshold scores so bikes, riders, and pedestrians are not dropped by cross-class suppression or `supervision`'s unconfirmed-track score threshold, and expands the foreground ground ROI (`min_y - 4.5 m`) so crosswalk pedestrians and foreground two-wheelers stay tracked at full CPU speed.
- A brief `15 ms` yield outside the channel lock between Engine 3 frames keeps WebSockets, MJPEG streams, Pause/Play, and `reset_demo` responsive on CPU.

**Lanes, PET & Phase Pressure:**
- **Virtual lanes**: A background worker runs DBSCAN (`eps = 1.8`, `min_samples = 3`) every `2 s` over the latest `200` trajectories of at least `8 m` to extract directional lane corridors and widths.
- **PET conflicts**: Tracks are mapped by bottom-center ground contact into a `1 m` grid with linear interpolation across cell boundaries. Opposing crossings with `0.05 s <= PET < 1.5 s` (and heading difference `> 25°` for vehicle–vehicle pairs, excluding co-moving rider/two-wheeler pairs and `5 s` per-pair duplicates) are promoted, keeping up to `24` two-frame conflict replays (`A exit` + `B entry`) in RAM.
- **Max-pressure**: Computes positive `upstream - downstream` vehicle footprint occupancy per phase, overriding effective pressure to `0` when downstream occupancy reaches `75%` (spillback).

---

### 04 · Zen Map & PHYD (Tier 3)

- Subscribes to the shared `WorldState` bus (`500` most recent hotspots and `500` friction tokens in RAM).
- Compares **Fastest route** (ETA-minimized) against **SAHAJ Zen route** (ETA + `0.8 min` per stress unit) over a 13-waypoint, 14-segment Powai (IIT Bombay) → BKC graph derived from OSRM/OpenStreetMap geometry.
- Hazards within `100 m` add `12` stress units for a friction token or `16` (`+4` per additional conflict, capped at `28`) for a junction hotspot. Falls back to bundled vector geometry when CARTO map tiles are offline.
- **PHYD ledger** starts at `50` defensive skill points (capped at `100`), with illustrative `5%` (`65+`) and `10%` (`80+`) discount tiers. Duplicate reviews link to the original event without double-counting. **Reset demo** clears in-memory bus state while keeping locked disk receipts intact.

---

## API & WebSocket Reference

| Endpoint | Purpose |
| --- | --- |
| `GET /api/clips` | List available video filenames in `data/clips/` and manifest brake presets |
| `POST /api/engine1/playback`, `/api/engine2/playback`, `/api/engine3/playback` | Control `clip`, `playing`, `seek_sec` (and `junction` for Engine 3) |
| `POST /api/engine1/calibrate` | Start 1-second zero-center cabin gaze calibration |
| `GET /api/engine3/config` | Fetch active junction calibration and available junction IDs |
| `POST /api/engine3/homography` | Apply updated `image_points` (and optional `ground_points` / `geo_points`) |
| `GET /api/engine3/conflict/{event_id}` | Fetch the 2-frame JPEG replay payload for a promoted PET conflict |
| `GET /api/engine1/road_feed`, `/cabin_feed`, `/api/engine2/feed`, `/api/engine3/cctv_feed` | Live MJPEG video streams |
| `WS /ws/engine1`, `/ws/engine2`, `/ws/engine3` | Real-time validated telemetry and playback status |
| `POST /api/engine2/trigger` | Trigger harsh-brake review now or at `{"timestamp": sec}` |
| `GET /api/engine2/dispute/{event_id}/{sheet,clip,verify}` | Download contact sheet, locked MP4 clip, or run live SHA-256 verification |
| `GET /api/tier3/routes`, `WS /ws/tier3?v=2` | Corridor route comparison, active markers, and full Tier 3 bus state |
| `GET /api/tier3/friction/{token_id}` | Serve raw DPDP-aligned friction token JSON bytes |
| `POST /api/tier3/reset_demo` | Reset in-memory bus, hotspots, tokens, and ledger while keeping disk disputes |

Schemas are defined in [backend/schemas.py](backend/schemas.py) and mirrored in [frontend/src/types/sahaj.ts](frontend/src/types/sahaj.ts) and [frontend/src/types/fairness.ts](frontend/src/types/fairness.ts).

---

## Verification & Diagnostics

Run the automated test suites from the repository root:

```powershell
# 1. Python unit & integration suite (59 tests)
.\.venv\Scripts\python.exe -m pytest tests/ -q

# 2. Frontend TypeScript check & Vite production build
Set-Location frontend
npm.cmd run build

# 3. End-to-end Playwright browser suite (headless Microsoft Edge, 4 tests)
npx.cmd playwright test --reporter=list
```

To run the offline diagnostic against the four real recordings in `data/clips/` (contact sheets are written to `.cache/`):

```powershell
.\.venv\Scripts\python.exe scripts/diagnose_real_clips.py
```

On the bundled `clip4_junction_a.mp4` (`39 s`), both the offline diagnostic and sequential live Engine 3 playback detect **3 virtual lanes** and **60 promoted PET crossing candidates**.

---

## License & Attributions

- Original source code is licensed under **GNU Affero General Public License v3.0 only** (`AGPL-3.0-only`); see [LICENSE](LICENSE).
- Downloaded weights (`yolo11n.pt`, `face_landmarker.task`), user-supplied clips, and external map tiles retain their respective terms ([Ultralytics licensing](https://www.ultralytics.com/license), [OSRM route API](https://project-osrm.org/docs/v5.24.0/api/#route-service), [OpenStreetMap / ODbL](https://www.openstreetmap.org/copyright)).
- See [CONTRIBUTING.md](CONTRIBUTING.md) for PR guidelines and [SECURITY.md](SECURITY.md) for reporting vulnerabilities.
