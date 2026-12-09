# SAHAJ

Spatial-Attention & Hazard-Aware Joint Vision is a Windows road safety prototype. Engine 1 pairs road hazards with cabin gaze. Engine 2 locks evidence around a brake event, reviews the approach and publishes a coaching or reward entry. Engine 3 projects junction tracks onto a metric ground plane. The live map uses road-friction tokens and junction near misses to compare routes from Powai to BKC.

## About

The console runs FastAPI, OpenCV, YOLO11n, ByteTrack and MediaPipe locally. A React dashboard displays the video evidence and a Leaflet route comparison. Model downloads, a webcam for cabin gaze and locally supplied clips are required for the full demo.

| Stage | Recording in `data/clips/` | What to inspect |
| --- | --- | --- |
| Driver attention | `clip1_gaze_hazards.mp4` | Compare hazard bearing, gaze dwell and stereo cue timing. |
| Brake review | `clip2_defensive_brake.mp4`, `clip3_avoidable_risk.mp4` | Trigger manually at 7.0 s or 11.5 s to inspect the contact sheet and verify the receipt. |
| Junction radar | `clip4_junction_a.mp4` | Open a promoted crossing to compare the two source frames. |
| Zen map | Shared event bus | Observe the effect of a token or junction conflict on route stress. |

## Verification snapshot

The Python suite passed 58 tests. The freeze run also passed four headless Edge tests, the Vite build and Ruff. On the real dashcam clip, two of five annotated hazard windows had target matches. Both brake recordings stayed below the automatic trigger threshold. On the junction recording, the diagnostic found three virtual lanes and promoted 60 crossing candidates in 39 playback seconds. These counts describe one recording and its example calibration.

Run `.\.venv\Scripts\python.exe scripts/diagnose_real_clips.py` from the project root after installing the models and placing the four recordings and their annotated `MANIFEST.json` in `data/clips/`. The diagnostic uses the manifest to score the dashcam hazard windows and writes brake contact sheets to `.cache/`. Read the per-window results even when the command exits successfully.

## Windows setup

Use 64-bit Python 3.11 and Node.js 22.12+ with npm. The commands below start in the project directory. Python 3.11 is the tested target for the pinned MediaPipe wheel. On systems using a different Python launcher, substitute the path to a Python 3.11 executable in the first command. The environment can run inference on CPU.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/download_models.py
.\.venv\Scripts\python.exe -m pytest tests/
Set-Location frontend
npm.cmd ci
npm.cmd run build
```

The downloader verifies both model archives against SHA-256 digests and replaces partial or corrupt files. Model weights and user clips are Git-ignored. Place your footage in `data/clips/`, for example `clip1_gaze_hazards.mp4` and `clip4_junction_a.mp4`. The clip list refreshes while the console is open.

Start FastAPI in one PowerShell terminal.

```powershell
.\.venv\Scripts\uvicorn.exe backend.main:app --reload
```

Start Vite from the repository root in a second terminal and open the local URL it prints (normally http://localhost:5173).

```powershell
Set-Location .\frontend
npm.cmd run dev
```

With the virtual environment activated, the equivalent backend command is `uvicorn backend.main:app --reload`. Vite proxies `/api` and `/ws` to 127.0.0.1:8000. Keep a single Uvicorn worker so the camera, trackers and in-memory bus have one owner. Use Ctrl+C in both terminals to stop.

## Driver attention

1. Open **Driver attention**, select a dashcam clip and allow Windows desktop apps to access webcam 0. Close any application holding the camera exclusively. OpenCV tries DirectShow first, then the default backend.
2. Look straight ahead and select **Zero-center calibrate (1s)**. Hold your head and eyes steady until calibration finishes. The cabin preview is mirrored. Gaze calculations use the original pixels and report road-left as a negative bearing.
3. Select **Enable stereo audio**. Stereo headphones make it easier to check direction. The browser decodes bundled spoken cues and routes both oscillators and speech through Web Audio panners.
4. Use the dashboard to compare each road bearing against the green attention cone. Compare backend cue commands with the always-alert baseline. Zero-cue episodes count on closure, while attended episodes and hard-floor escalations are tracked separately.

The road tracker uses COCO road classes and supports custom label aliases for auto-rickshaws. Stock YOLO11n has no auto-rickshaw class. Inference estimates TTC from image expansion over a short baseline. It fits inverse scale to reduce box jitter, smooths scale and derivative with a 0.25 update gain, then checks growth against optical flow. If flow is inconclusive, a consistent rapid expansion can independently trigger the sub-0.9 s emergency rule. Turning, camera zoom, texture loss and occlusion can affect that estimate. An unavailable TTC is displayed as a dash.

A missing face, stale face sample or bilateral blink above 0.55 revokes suppression. Each fresh aligned frame interval credits at most 100 ms toward the 250 ms threshold. Unreliable iris geometry, low eye-region contrast or closed eyes switch tracking to head yaw with a narrower cone. PERCLOS measures time closed over observed time in the rolling 30-second window. Unobserved intervals do not count as open eyes. A newly urgent alert can interrupt the normal 1.5-second cooldown. This is a demonstration of warning logic; the thresholds and attention estimates have not been validated for driving use.

## Junction radar and calibration

The bundled `junction_a` configuration is an **example geometry** with a 1280 × 720 reference image and a nominal 12 × 10 ground rectangle. Its distances become meaningful for your clip only after matching the anchors to measured ground locations. There are no surveyed geographic anchors in the example.

1. For each camera, put four corresponding pixel and measured ground points in `data/configs/junctions.json`. Order each set around its perimeter, matching the same physical corner at each index. Define upstream and downstream polygons in the same meter coordinate system. Each phase references one approach and one exit. Optionally supply four corresponding `geo_points` in latitude, longitude order.
2. Open **Junction radar**, select the CCTV clip, then **Edit four anchors**. Drag the circles or edit the numeric coordinates. **Apply homography** takes effect for the running session. Edit the JSON file to retain a calibration after restart. Reference coordinates scale to the incoming frame dimensions.
3. Track locations come from the bottom-center contact point. Heading uses the metric +X axis as zero, increasing toward +Y. The canvas renders to scale with +Y upward. Stationary or newly initialized tracks have limited heading observability.
4. Virtual lanes appear after three compatible trajectories of at least 8 m each. The background worker recomputes every two seconds. PET interpolates entry and exit times along straight segments between consecutive contact points. The radar shows the latest 12 promoted crossings. Open a row to inspect the two source frames from the 24-event RAM archive. Unverified scale or timing yields playback-second candidates and simulated route penalties.
5. Pressure equals the positive part of upstream minus downstream footprint occupancy. At 75% downstream occupancy or above, spillback overrides effective pressure to zero. These outputs are advisory.

Four correspondences determine a homography exactly. Hartley normalization improves conditioning and invalid quadrilaterals are rejected. A geometrically valid but misplaced anchor can still bias every metric result. Use a fixed camera and check an independent measured distance on the road plane.

## API and Tier 3

### Causal fairness demo

Open **Causal fairness** and select **Defensive evasion** or **Open highway brake (abstention)** once the corresponding MP4 appears. The selector refreshes the clip inventory every five seconds. The two names identify the presenter’s recordings. Event classification uses frames and telemetry independently of the filename. Presenter webcam observations are excluded from recorded-driver scoring.

Normal playback keeps at most 90 timestamped 640 × 360 BGR frames in RAM (about 59.3 MiB of frame pixels). The waveform combines upward pitch flow in the upper band with a decrease in radial road-plane expansion. It is a dimensionless visual brake proxy. A threshold crossing at or above 0.40 can trigger a review, with a four-second clip-time cooldown. **Trigger harsh brake** uses the selected playback timestamp, including while paused.

For a trigger at T, the worker builds 90 output frames at 30 fps starting at T−2.5 s. It uses buffered frames and reads missing frames, including post-roll, from the same recording. At a clip boundary the nearest available frame is held. The JPEG headers show source timestamps. Event-only tracking measures lead TTC and lateral entry on that recording. The receipt records trigger provenance and the peak proxy over the final half-second. Original waveform coverage requires at least two samples within the final half-second, with endpoint and adjacent gaps no larger than 0.20 s. Incomplete coverage triggers reconstruction with detector warm-up. The inspector uses the exact JPEG submitted for review.

Without credentials the verdict uses deterministic telemetry rules and the change in the size of a dark road-region component across panels. A defensive reward also requires a visual brake proxy of at least 0.020. This threshold retained the animal observations at 6.5, 7.0 and 7.5 seconds in the demo recording and rejected the stationary control. It does not establish physical deceleration or prove why the driver braked. Insufficient evidence yields a neutral review with zero fault and zero score adjustment. For live review, configure either provider in the backend environment, or copy `.env.example` to a private `.env` and launch:

```powershell
.\.venv\Scripts\uvicorn.exe backend.main:app --reload --env-file .env
```

A configured provider receives the three road panels and numeric facts only when a review starts. Gemini takes precedence when both keys are present. The VLM stage targets two seconds and has a 3.5-second request deadline. Invalid replies and network failures use the labeled offline path. The displayed latency covers inference and fallback. Video analysis and encoding take additional time.

Evidence is stored under `runtime/disputes/`. The locker uses H.264 with an MP4V fallback and records the selected codec. SHA-256 covers the MP4 bytes followed by sorted compact UTF-8 telemetry JSON and verdict JSON. The service verifies the receipt before publishing a ledger entry. **Verify SHA-256 receipt** reads the evidence again and the UI compares the digest against the published receipt. A local hash establishes integrity relative to that receipt. Anyone controlling both the storage and the reference receipt could replace both.

### Zen map and reward ledger

Open **Zen map & PHYD** in another tab before triggering a brake or playing a junction clip. The map subscribes to the shared bus. Defensive events add a field-validated H3 resolution-9 token and a reward together. Coaching events update only the ledger. A duplicate review links to the original event and awards no additional token or score change. The standalone token endpoint serves the exact counted UTF-8 bytes. Replay and seek on Engine 3 clear only that junction/clip’s PET history. **Reset demo** clears the bus and score for a new round and preserves locked evidence files.

The bundled graph contains 13 waypoints and 14 directed road segments. Geometry and base durations come from OSRM driving routes using OpenStreetMap. Baseline stress and the weight of 0.8 minutes per stress unit are demo parameters. Hazards within 100 m of a segment add 12 stress units for a friction token or 16 for a junction with one promoted conflict. Additional conflicts add four per junction up to a total penalty of 28. Dijkstra minimizes ETA for the fastest route and ETA plus weighted stress for Zen. The UI caps reported stress at 100. Hazards remain active while retained in the in-memory demo bus. The offline map keeps the bundled vectors and pins when CARTO tiles are unavailable. [OSRM route API](https://project-osrm.org/docs/v5.24.0/api/#route-service) · [OpenStreetMap attribution and ODbL](https://www.openstreetmap.org/copyright)

The recordings have no supplied GPS. Engine 2 uses a labeled fixed demo anchor on the Mumbai graph. Engine 3 uses geographic PET coordinates when configured and a labeled demo anchor for the example junction otherwise. Route durations are baseline estimates. The PHYD ledger starts at 50 skill points and caps at 100. The 5% and 10% illustrative discount tiers begin at 65 and 80 points. Insurer approval, legal compliance certification and real premium calculations are outside this demo.

| Endpoint | Operation |
| --- | --- |
| `GET /api/clips` | List local video filenames and any brake-trigger presets from the clip manifest |
| `POST /api/engine1/playback`, `POST /api/engine3/playback` | Set any of `clip`, `playing`, `seek_sec` and, for Engine 3, `junction` |
| `POST /api/engine1/calibrate` | Begin collecting the next second of observed center gaze |
| `GET /api/engine3/config` | Return the current calibration and available junction IDs |
| `POST /api/engine3/homography` | Apply `junction` and `image_points`, optionally replacing `ground_points` and `geo_points` |
| `GET /api/engine1/road_feed`, `GET /api/engine1/cabin_feed`, `GET /api/engine3/cctv_feed` | MJPEG image streams |
| `/ws/engine1`, `/ws/engine3` | WebSocket snapshots with playback status, source time and validated engine telemetry |
| `/ws/tier3` | Versioned snapshot with `hotspots` and `friction_tokens` |
| `POST /api/engine2/playback`, `GET /api/engine2/feed`, `/ws/engine2` | Clip controls, MJPEG, waveform and event state |
| `POST /api/engine2/trigger` | Trigger now, or pass an exact clip time as `{"timestamp":3.0}` |
| `GET /api/engine2/dispute/{event_id}/{sheet,clip,verify}` | Evidence JPEG, MP4 or live verification |
| `GET /api/tier3/routes`, `/ws/tier3?v=2` | Route comparison and full live map/ledger snapshot |
| `GET /api/tier3/friction/{token_id}` | Anonymous raw JSON wire payload and exact content length |
| `POST /api/tier3/reset_demo` | Start a clean presentation round |

`backend/schemas.py` defines the payloads and `frontend/src/types/sahaj.ts` mirrors them. The capture thread overwrites a single latest-frame slot. Slow subscribers share results and do not start additional inference pipelines. On seek or loop, each engine discards tracking and trajectory history so timestamps from different passes do not mix. Clip time drives TTC, speed and PET. Monotonic cabin time drives gaze freshness and dwell.

Each qualifying PET event is appended once per pair per five seconds to `WorldState.add_pet`. On loop or seek, the current clip’s hotspots for that junction are cleared before its next pass. Tier 3 retains the most recent 500 hotspots and 500 friction tokens in memory. Engine 2 can call `add_friction(source, token_bytes)` with up to 500 bytes. Future routing clients can consume geographic hotspots over the Tier 3 WebSocket when geographic anchors are present. Clip timestamps and wall-clock receipt times are separate fields.

## Browser verification

The Windows browser test launches its own Vite and FastAPI instances on ports 15173 and 18745 and opens headless Microsoft Edge. It creates temporary videos from images packaged with Ultralytics and uses those videos as road and cabin input. It exercises the real weights, MJPEG streams, WebSockets, audio unlock, calibration, pause, metric display and anchor editor. It checks the narrow viewport for overflow. The test needs the downloaded models and the project-local Python environment.

```powershell
Set-Location .\frontend
npx.cmd playwright test
```

The Python suite checks noisy-box TTC against known closing time, optical flow, gaze calibration and dwell, projective accuracy, directional lane clustering, PET filtering and deduplication, area occupancy, Tier 3 publication, capture playback controls and API contracts. Physical webcam orientation, audible speaker placement and the accuracy of a surveyed site calibration require checks with the intended equipment and footage.

## License and contributions

SAHAJ's original source code is licensed under the GNU Affero General Public License, version 3 only (SPDX identifier `AGPL-3.0-only`). The full terms are in [LICENSE](LICENSE).

Dependencies, downloaded model weights, external map tiles and contributor-supplied footage retain their respective terms. Check the model provider's terms before redistributing weights. The clip directory accepts locally supplied recordings. The project license grants no rights to those recordings. See [Ultralytics licensing](https://www.ultralytics.com/license) and [OpenStreetMap attribution](https://www.openstreetmap.org/copyright).

For patches and bug reports, read [Contributing](CONTRIBUTING.md). For sensitive findings, follow the [security policy](SECURITY.md).
