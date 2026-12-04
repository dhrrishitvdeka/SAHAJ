from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

Point = tuple[FiniteFloat, FiniteFloat]
Quad = Annotated[list[Point], Field(min_length=4, max_length=4)]
Box = tuple[float, float, float, float]
RoadClass = Literal[
    "person", "bicycle", "motorcycle", "auto_rickshaw", "car", "bus", "truck"
]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Playback(Contract):
    clip: str | None = None
    junction: str | None = None
    playing: bool | None = None
    seek_sec: float | None = Field(default=None, ge=0)


class Calibration(Contract):
    junction: str
    image_points: Quad
    ground_points: Quad | None = None
    geo_points: Quad | None = None


class Movement(Contract):
    id: str
    upstream: str
    downstream: str


class Junction(Contract):
    scale_verified: bool = False
    timing_verified: bool = False
    source_clock_note: str = ""
    image_points: Quad
    ground_points: Quad
    image_size: tuple[int, int]
    geo_points: Quad | None = None
    approaches: dict[str, list[Point]]
    exits: dict[str, list[Point]]
    phases: list[Movement]
    clip: str | None = None


class Gaze(Contract):
    eyes_closed: bool | None = None
    fused_gaze_deg: float | None
    head_yaw_deg: float | None
    iris_offset_deg: float | None
    perclos_30s: float
    fallback_mode: Literal["NONE", "HEAD_YAW_ONLY", "NO_FACE_FAILSAFE"]
    adaptive_cone_deg: float
    calibrating: bool
    calibrated_offset_deg: float


class RoadTrack(Contract):
    track_id: int
    cls: RoadClass
    bbox: Box
    azimuth_deg: float
    ttc_sec: float | None
    state: Literal[
        "CLEAR", "TTC_UNAVAILABLE", "SEEN_SILENT", "UNSEEN_ALERT", "HARD_FLOOR_OVERRIDE"
    ]
    dwell_seen_ms: float


class AudioCommand(Contract):
    event_id: int
    track_id: int
    pan: float
    message: Literal["Watch Left", "Watch Right", "Watch Ahead"]
    ttc_sec: float
    urgent: bool


class Engine1FramePayload(Contract):
    timestamp: float
    gaze: Gaze
    tracks: list[RoadTrack]
    audio_cmd: list[AudioCommand]
    closed_episodes: int
    zero_cue_episodes: int
    ever_attended_episodes: int
    urgent_escalations: int
    baseline_cues: int
    sahaj_cues: int
    cues_avoided: int


class BevTrack(Contract):
    track_id: int
    cls: RoadClass
    bbox: Box
    x_m: float
    y_m: float
    heading_deg: float
    speed_mps: float
    footprint_l_m: float
    footprint_w_m: float


class Lane(Contract):
    lane_id: int
    points: list[Point]
    half_width_m: float


class PETEvent(Contract):
    event_id: str | None = None
    verified: bool = False
    cell: tuple[int, int] | None = None
    exit_a: float | None = None
    track_ids: tuple[int, int]
    classes: tuple[RoadClass, RoadClass]
    x_m: float
    y_m: float
    timestamp: float
    pet_sec: float
    delta_psi_deg: float
    lat: float | None = None
    lng: float | None = None


class Pressure(Contract):
    phase_id: str
    upstream_occ: float
    downstream_occ: float
    pressure: float
    spillback_active: bool
    advisory: str


class Engine3FramePayload(Contract):
    promoted_count: int = 0
    unverified_candidates: int = 0
    timestamp: float
    junction: Junction
    tracks: list[BevTrack]
    pet_events: list[PETEvent]
    lanes: list[Lane]
    phases: list[Pressure]
