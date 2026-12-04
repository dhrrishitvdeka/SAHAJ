export type Point = [number, number];
export type Box = [number, number, number, number];
export type RoadClass =
  | "person"
  | "bicycle"
  | "car"
  | "motorcycle"
  | "bus"
  | "truck"
  | "auto_rickshaw";
export type WatchMessage = "Watch Left" | "Watch Right" | "Watch Ahead";
export type HazardState =
  | "TTC_UNAVAILABLE"
  | "CLEAR"
  | "UNSEEN_ALERT"
  | "SEEN_SILENT"
  | "HARD_FLOOR_OVERRIDE";

export interface StreamStatus {
  status: string;
  error: string | null;
  playing: boolean;
  clip: string | null;
  timestamp?: number;
  position_sec?: number;
  duration_sec?: number;
}

export interface Gaze {
  fused_gaze_deg: number | null;
  head_yaw_deg: number | null;
  iris_offset_deg: number | null;
  perclos_30s: number;
  eyes_closed: boolean | null;
  fallback_mode: "NONE" | "HEAD_YAW_ONLY" | "NO_FACE_FAILSAFE";
  adaptive_cone_deg: number;
  calibrating: boolean;
  calibrated_offset_deg: number;
}

export interface Hazard {
  track_id: number;
  cls: RoadClass;
  bbox: Box;
  azimuth_deg: number;
  ttc_sec: number | null;
  state: HazardState;
  dwell_seen_ms: number;
}

export interface AudioCommand {
  event_id: number;
  track_id: number;
  pan: number;
  message: WatchMessage;
  ttc_sec?: number;
  urgent: boolean;
}

export interface Engine1Frame extends StreamStatus {
  gaze?: Gaze;
  tracks?: Hazard[];
  audio_cmd?: AudioCommand[];
  suppressed_silent_count?: number;
  closed_episodes?: number;
  zero_cue_episodes?: number;
  ever_attended_episodes?: number;
  urgent_escalations?: number;
  baseline_cues?: number;
  sahaj_cues?: number;
  cues_avoided?: number;
}

export interface BevTrack {
  track_id: number;
  cls: RoadClass;
  bbox: Box;
  x_m: number;
  y_m: number;
  heading_deg: number;
  speed_mps: number;
  footprint_l_m: number;
  footprint_w_m: number;
}

export interface VirtualLane {
  lane_id: number;
  points: Point[];
  half_width_m: number;
}

export interface PetEvent {
  event_id: string;
  verified: boolean;
  track_ids: [number, number];
  classes: [RoadClass, RoadClass];
  x_m: number;
  y_m: number;
  pet_sec: number;
  delta_psi_deg: number;
  timestamp: number;
  lat?: number | null;
  lng?: number | null;
}

export interface Phase {
  phase_id: string;
  upstream_occ: number;
  downstream_occ: number;
  pressure: number;
  spillback_active: boolean;
  advisory: string;
}

export interface Junction {
  scale_verified?: boolean;
  timing_verified?: boolean;
  image_points: Point[];
  ground_points: Point[];
  geo_points?: Point[] | null;
  image_size: Point;
  approaches: Record<string, Point[]>;
  exits: Record<string, Point[]>;
  phases: { id: string; upstream: string; downstream: string }[];
  clip?: string;
}

export interface Engine3Frame extends StreamStatus {
  promoted_count?: number;
  unverified_candidates?: number;
  tracks?: BevTrack[];
  lanes?: VirtualLane[];
  pet_events?: PetEvent[];
  phases?: Phase[];
  junction?: Junction;
}

export interface JunctionResponse {
  junction: string;
  config: Junction;
  junctions: string[];
}

export interface PlaybackRequest {
  clip?: string;
  playing?: boolean;
  seek_sec?: number;
  junction?: string;
}

export const classLabel = {
  person: "Person",
  bicycle: "Bicycle",
  car: "Car",
  motorcycle: "Motorcycle",
  bus: "Bus",
  truck: "Truck",
  auto_rickshaw: "Auto-rickshaw",
} satisfies Record<RoadClass, string>;
