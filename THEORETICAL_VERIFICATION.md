# SAHAJ theoretical verification brief

**Review question.** Given what the prototype observes, under which assumptions do its estimates and decisions follow? In particular, can a driver alert be suppressed incorrectly, or can a junction event look physically meaningful despite erroneous geometry or timing?

SAHAJ is a Windows hackathon prototype for the Maruti Suzuki Innovation Ideathon at IIT Bombay i-HACK 2026. Engine 1 combines recorded road video with live cabin gaze and stereo alerts. Engine 3 converts fixed-camera junction video into metric tracks, virtual lanes, near-miss events and signal advisories. Phase 2 connects Engine 2 brake receipts, friction tokens and the Leaflet route comparison through the same Tier 3 bus.

## Instructions for the reviewer

Work from this brief alone if necessary. If the project is attached, use the source locations below to check implementation claims. For each numbered claim, give a verdict of **supported**, **conditional**, **contradicted**, or **insufficient evidence**. Show the decisive calculation, assumption or counterexample. Distinguish mathematical correctness, implementation agreement and real-world validity. Where the brief and code differ, cite the file and function. Attribute previously reported test results to the build record. Only claim independent execution for commands you actually ran.

## 1. Apparent expansion estimates time to contact

For a rigid object with fixed orientation, constant focal length and closing depth Z, image scale s = √(box width × box height) is proportional to 1/Z. Differentiating s = k/Z gives ṡ = −kŻ/Z² and s/ṡ = −Z/Ż, in seconds. Constant closing velocity makes this the remaining time to the camera-depth plane. A collision also requires the object's future path to intersect the ego vehicle.

The implementation fits a slope to inverse scale over at most 0.65 s, converts that slope to a scale derivative and applies a 0.25 measurement gain to predicted scale and derivative. The normal path requires four positive filtered derivatives above 0.5 px/s, a baseline of at least 0.45 s, an absolute bearing at most 42°, and optical-flow confirmation. Before calling goodFeaturesToTrack, the flow check crops the previous bounding box inward by 15% on each side. It fits a partial affine transform to tracked image features and requires fitted scale above 1.001 with at least four inliers and 60% support. When flow is inconclusive, an emergency path requires the same bearing and growth checks, at least 0.2 s of measurements, inverse-scale regression R² ≥ 0.90 and both raw-fit and filtered TTC below 0.9 s. Measured non-expansion vetoes this path. Returned TTC is clipped to 0.2–10 s. Bearing is atan2(cx − W/2, fx), with fx = W/[2 tan(FOV/2)].

**Calculate.** For W = 1280 px and FOV = 100°, fx ≈ 537 px. A box centered at x = 320 px is about 30.8° left. For s(t) = 800/(4 − t) px, at t = 2 s the scale is 400 px, the derivative is 200 px/s and the ideal TTC is 2 s. Explain whether a camera zoom toward a stationary scene can satisfy both the scale and flow checks. Trace what happens to the gate if a genuinely approaching object has too little texture for optical flow.

Source locations: `backend/engine1_gaze/road_tracker.py`, `ScaleTTC.update` and `flow_expands`.

## 2. Gaze evidence can suppress an alert under a precise temporal rule

MediaPipe FaceLandmarker supplies a facial transformation matrix, iris landmarks and blink blendshapes. The implementation extracts signed yaw from the matrix's forward axis. Each iris displacement from its eye midpoint is divided by the eye half-width. The mean offset is scaled by −25° in the original cabin image. Fused gaze is yaw plus iris contribution minus the center-calibration offset. The preview is mirrored after inference. Calibration establishes one angular offset. Check whether that can also correct a reversed axis, a gain error or camera parallax.

PERCLOS is closed-eye time divided by observed time in a rolling 30 s window. Both blink scores must exceed 0.55. The cone half-angle is max(12°, 24° − 25° × PERCLOS). Head-yaw-only fallback multiplies the result by 0.8. A missing face or cabin sample older than 0.5 s revokes suppression. Clip time drives road motion. Monotonic cabin and processing times drive gaze freshness, dwell and cooldown.

**Trace one track.** Use TTC = 2.0 s, bearing +10°, aligned gaze and fresh samples at 0, 100, 200, 249 and 250 ms. Silence starts at 250 ms. Each fresh sample interval contributes at most 100 ms. Reusing the first cabin timestamp for all calls gives zero accumulated dwell. After silence, a valid gaze mismatch can retain prior dwell for up to 1.2 s. A no-face sample or both blink scores above 0.55 clears it on the next gate decision, including a closure observed between road frames. At PERCLOS = 0.60 the half-angle is 12°, or 9.6° with head yaw only. Inspect the consequence of eyes being closed while head yaw remains aligned.

At TTC = 0.90 s the normal gate still applies. At 0.70 s the hard-floor state wins even for aligned gaze. The first urgent command can preempt a normal 1.5 s cooldown. Repeated urgent frames remain subject to cooldown. Missing TTC inside the bearing corridor yields TTC_UNAVAILABLE. A current gaze mismatch revokes silence immediately. Determine exactly which hard-floor guarantee follows from this ordering. Also test whether two aligned samples 400 ms apart establish continuous attention throughout that interval.

**Interpretation.** Evaluate the claim that these decisions demonstrate “causal suppression.” Identify what the state machine establishes about the cause of a software decision, and what evidence would establish that the driver consciously recognized the hazard or benefited from silence.

Source locations: `backend/engine1_gaze/gaze_estimator.py`, `causal_gate.py` and `service.py`.

## 3. Four correspondences support metric projection on one road plane

The input is four matched corners in reference-image pixels and surveyed ground coordinates in meters. Both point sets are centered and scaled to mean radius √2. If A and B normalize source and destination respectively, the recovered image-to-ground matrix is H = B⁻¹ Hnormalized A. Projection divides the first two homogeneous coordinates by the third. Only the bounding box's bottom-center pixel is projected. Track speed is displacement divided by elapsed clip time over up to five observations. Heading updates after at least 0.5 m of displacement between smoothed positions. The position EMA weights the new observation by 0.35 and the previous estimate by 0.65.

**Calculate.** Take H with rows (0.1, 0, 0), (0, −0.1, 20), (0, 0, 1). Box (80, 40, 120, 150) maps to (10, 5) m. Using its center would give (10, 10.5) m. A subsequent displacement of (3, 4) m over 0.5 s yields 10 m/s at 53.13° from metric +X. Trace the sign change when drawing this heading on a canvas whose y-axis points down.

**Challenge.** A homography has eight degrees of freedom up to scale. Explain why four nondegenerate pairs can fit a misplaced anchor with negligible training residual, even when the solver requests RANSAC. Specify an independent ground-distance measurement that could falsify the calibration. Consider a cropped video, an occluded tire contact point and a road surface on a different plane. The supplied junction geometry is illustrative.

Source locations: `backend/engine3_iccc/homography.py`, `service.py`, `data/configs/junctions.json` and `frontend/src/components/BevRadar.tsx`.

## 4. Trajectory clustering estimates recurring travel corridors

Paths at least 8 m long are resampled to 15 equal arc-length positions. The pairwise distance is the mean Euclidean distance between corresponding positions. A wrapped difference above 45° between endpoint-displacement headings sets the distance to 999 m. DBSCAN uses a precomputed distance matrix, ε = 1.8 m and at least three samples. Each cluster yields a smoothed mean centerline and half-width equal to the population standard deviation of signed lateral offsets plus 0.5 m. Recalculation runs on a background worker about every two seconds when frames arrive.

**Calculate.** Use three 12 m eastbound straight paths at lateral offsets −0.2, 0 and +0.2 m. Replicate them 4 m north and add a westbound copy of the first group. Explain why this fixture yields three clusters and why the first half-width is about 0.663 m. Is the matrix asymmetric, or does direction enter through point ordering and the heading filter? Then add intermediate tracks spaced within ε between the eastbound groups. Decide whether density connectivity can merge them even though their original centers remain 4 m apart. Consider two observations of the same lane starting at different longitudinal positions.

Source locations: `backend/engine3_iccc/virtual_lanes.py`, `resample` and `cluster_lanes`.

## 5. PET detects a sampled, cell-based conflict

Post-encroachment time (PET) is estimated from successive occupancy of the same 1 m square by different track IDs. The implementation uses floor(x), floor(y), which preserves uniform cells below zero. Cell crossings use linear interpolation between consecutive contact points. Disappearance ends a visit without observed clearance and cannot promote a conflict. A jump spanning more than 256 grid boundaries is treated as a discontinuity with only the endpoint recorded. The later track must enter 0.05 s or more and strictly less than 1.5 s after that recorded exit. Vehicle pairs require known headings with a wrapped difference strictly above 25°. A person or bicycle bypasses the heading condition. Qualifying unordered pairs are deduplicated for five seconds.

| Earlier and later occupant | Gap | Heading difference | Expected event |
| --- | ---: | ---: | --- |
| Car and car | 0.80 s | 5° | No |
| Car and car | 1.10 s | 70° | Yes |
| Car and bicycle | 1.20 s | 5° | Yes |
| Car and car | 0.05 s | 25° | No |
| Car and car | 1.50 s | 90° | No |

**Challenge.** At 15 m/s and 10 processed frames/s, a contact point moves 1.5 m between observations. Calculate entry and exit times for a crossing that occurs entirely between samples, then consider a curved path that violates the linear interpolation assumption. Conversely, show how a temporary occlusion can register an exit while the vehicle still occupies the cell. Explain the consequences of using contact points for PET while drawing full vehicle rectangles on the radar. When the same clip loops, track state and that clip’s junction hotspots reset. Check whether other clips and friction tokens survive the reset.

Source locations: `backend/engine3_iccc/pet_engine.py`, `service.py` and `backend/tier3_loop/world_state.py`.

## 6. Footprint-area pressure and spillback answer different questions

Each zone counts the full nominal area of each vehicle whose contact point lies inside or on its boundary. Pedestrians are excluded. Occupancy is the summed area divided by polygon area, capped at one. Each configured phase uses one upstream and one downstream zone. Effective pressure is max(0, upstream occupancy − downstream occupancy) below the spillback threshold. Downstream occupancy ≥ 0.75 forces effective pressure to zero and triggers a hold advisory.

**Calculate.** A nominal 4.0 × 1.7 m car contributes 6.8 m². In an 8 m² exit polygon it yields occupancy 0.85. With upstream occupancy 0.60, pressure is zero and spillback is active. With upstream occupancy 0.95, the raw difference is 0.10 and effective pressure is zero. Check the threshold again at downstream occupancy exactly 0.75. Explain the jump when a vehicle centroid proxy crosses the polygon boundary by a centimeter. Evaluate which additional assumptions a claim of signal-network throughput optimality would require. The prototype emits advisories.

Source locations: `backend/engine3_iccc/max_pressure.py`, `occupancy` and `pressures`.

## 7. Delivery, audio and the state bus

Capture overwrites one latest-frame slot per source. This bounds the application capture queue. Identify remaining latency in capture hardware, inference, JPEG encoding, transport and browser playback. Explain the timing tradeoff between dropping old frames and retaining enough observations for TTC or PET. The road and cabin feeds use distinct clocks, so a fresh gaze sample at processing time can still be paired with an older road image.

The audio command pans the ping by clamp(bearing/30°, −1, +1). Bearings within ±5° select “Watch Ahead.” Spoken left/right cues use full left/right pan. Work through a +15° alert, including audio unlock and what happens when another urgent cue is already playing. Distinguish a gate state, a backend command, rendered PCM samples and a driver hearing a cue. An attended episode can later escalate. The closed zero-cue count excludes any episode that emitted a cue or reached the hard floor.

Tier 3 protects revisions and append operations with one lock and returns a copied snapshot. Each event family retains up to 500 entries in process memory. The 500-byte friction-token limit applies to the raw canonical UTF-8 JSON bytes transmitted. Explain what a slow consumer can recover after 501 hotspot writes, and whether a process restart preserves earlier observations. Geographic hotspots require geographic anchors.

Source locations: `backend/video_source.py`, `backend/runtime.py`, `backend/main.py`, `backend/tier3_loop/world_state.py` and `frontend/src/audio/stereoAlert.ts`.

## Existing evidence and requested verdict

### Freeze verification on 5 December 2026

The seven claims above describe Phase 1. Engine 2 and Leaflet routing have since been implemented. The freeze suite recorded **49 passing pytest cases** and **4 passing Edge tests**. Ruff passed on the Python sources. The TypeScript/Vite production build passed. Edge played the H.264 evidence, verified the receipt, checked the standalone token body against its HTTP content length and observed a second open map update. A separate test modified one MP4 byte and observed verification fail.

A single synthetic friction event produced a 134-byte token in a direct routing check. The fastest path had an estimated 23.69 minutes and stress 19.3. Zen took 27.42 minutes with stress 5.5 and avoided that marker. These figures describe the bundled graph and demo weights. Live provider request formats and error paths were exercised with test transports. Paid API latency, generalization beyond the four demo recordings and actual insurance discounts remain unverified.

### Post-patch rerun on 4 December 2026

| Check | Command | Observed result |
| --- | --- | --- |
| Backend, from the project root | `.venv/Scripts/python.exe -m pytest tests/ -q` | 24 passed in 2.78 s. Starlette emitted one deprecation warning about the test client's use of httpx. |
| Headless Microsoft Edge, from `frontend/` | `npx.cmd playwright test` | 2 passed in 15.4 s. The audio test checked the left and right PCM channels for the ping and spoken cue. The console test exercised real inference, playback and calibration using temporary video inputs. |

At the time of this rerun, `data/clips/` contained only `.gitkeep`. The later freeze run used the four real recordings. A physical headphone listening check remains unverified.

### Initial build evidence

The initial implementation run recorded 20 passing Python tests, two passing Edge browser tests and a successful TypeScript/Vite production build. The TTC acceptance fixture used one random seed, 30 frames/s and independent Gaussian width and height noise with standard deviation 4 px. Across 56 post-warm-up estimates, maximum relative error was 7.1% and all estimates decreased. That test passes the optical-flow flag directly. A separate image test covers zoom and stationary texture. The browser tests used the real model weights with temporary video inputs and verified stereo channels electronically. The build record contains no field measurements of driver awareness, physical speaker placement, real-junction metric accuracy, near-miss recall or end-to-end alert latency.

Return a table with one row per numbered claim, its verdict, the decisive derivation or counterexample, and the narrowest wording justified for a hackathon presentation. Finish with the three highest-impact uncertainties. For each, give one experiment, its ground truth and a measurable failure criterion. Explicitly identify any conclusions that require repository access or field observations beyond this report.


## Evidence and publication rules

An urgent cue can interrupt another urgent cue only with a strictly lower valid TTC. Backend cue counts compare the attention gate with a separate always-alert cooldown on identical tracks. Zero-cue episodes count only on closure.

A prerecorded road clip supplies no paired cabin gaze. Without sustained positive lead evidence or paired live distraction, a tailgating accusation is withheld. Receipts distinguish original streaming samples from replayed visual motion estimates. Re-review within three seconds of an original credited event on the same recording returns a duplicate reference without another credit or token.

Conflict publication follows B's observed exit. The time gap remains B entry minus A exit, and both visits require observed crossings. Independently verified ground scale and acquisition timing are required for physical speed and verified PET labels. Other observations use playback seconds and simulated route pressure. Disjoint zones assign a shared boundary to one zone in deterministic order.

## Brake-review evidence limits

At manual trigger times of 6.5, 7.0 and 7.5 s on clip 2, the 25-degree animal-presence rule returned defensive evasion using observations in the preceding two seconds. The cow was last detected at 7.267 s in the final window. Presence alone can award 15 points even with a zero braking proxy. The reward is a demonstration score and cannot establish that braking was necessary.

A sparse waveform buffer with samples at 0 and 2.5 s can label the final half-second as original despite containing only one sample in that interval. Receipt verification checks the stored bytes. Independent checks of sampling coverage and causal attribution are still required. Duplicate defensive reviews emit no further token, although the token panel currently describes that empty state as coaching.
