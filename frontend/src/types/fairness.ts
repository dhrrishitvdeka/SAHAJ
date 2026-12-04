import type { StreamStatus } from "./sahaj";
export type Point = [number, number];
export interface TokenRow {
  id: number;
  raw_json: string;
  payload_bytes: number;
}
export interface Decision {
  verdict: "DEFENSIVE_EVASION" | "AVOIDABLE_RISK" | "INSUFFICIENT_EVIDENCE";
  root_cause: string;
  driver_fault_score: number;
  defensive_skill_delta: number;
  evidence_summary: string;
  coaching_note: string;
  confidence: number;
  inference_mode: string;
  latency_ms: number;
}
export interface Evidence {
  duplicate_of?: string | null;
  event_id: string;
  receipt_sha256: string;
  codec: string;
  verdict: Decision;
  telemetry: {
    peak_decel_g: number;
    gaze_on_road_pct_last_2s: number | null;
    new_lateral_track_entered_corridor: boolean;
    lead_vehicle_ttc_t_minus_2s: number | null;
    trigger_provenance: string;
    trigger_source: string;
    trigger_ts_s: number;
    clip: string;
  };
  friction: TokenRow | null;
}
export interface BrakeFrame extends StreamStatus {
  processing: boolean;
  event_error: string | null;
  event: Evidence | null;
  decel_g_equiv?: number;
  waveform?: { t: number; g: number }[];
  peak_brake_ts?: number | null;
}
export interface Route {
  eta_min: number;
  stress_score: number;
  hazards: string[];
  nodes: string[];
  polyline: Point[];
}
export interface Marker {
  id: string;
  kind: string;
  label: string;
  lat: number;
  lng: number;
  location_source: string;
}
export interface Routes {
  fastest_route: Route;
  zen_route: Route;
  markers: Marker[];
  bounds: [Point, Point];
  eta_delta_min: number;
  avoided_hazards: string[];
}
export interface LedgerRow {
  event_id: string;
  receipt_sha256: string;
  badge: string;
  note: string;
  delta: number;
  score: number;
  inference_mode: string;
}
export interface CityState {
  version: number;
  routes: Routes;
  skill_score: number;
  discount_tier: string;
  phyd_ledger: LedgerRow[];
}
