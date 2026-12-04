from dataclasses import dataclass
from itertools import count

EVENT_IDS = count(1)


def cone(perclos, fallback):
    return max(12.0, 24.0 - 25.0 * perclos) * (
        0.8 if fallback == "HEAD_YAW_ONLY" else 1.0
    )


@dataclass
class Attention:
    dwell: float = 0.0
    last: float | None = None
    last_seen: float = float("-inf")
    aligned: bool = False
    emitted: bool = False
    urgent: bool = False
    counted: bool = False


class CausalGate:
    def __init__(self):
        self.memory = {}
        self.cooldowns = {}
        self.suppressed = self.episodes = 0

        self.closed = self.zero = self.escalations = self.baseline = self.actual = 0
        self.shadow = {}

    def close(self, idx):
        episode = self.memory.pop(idx, None)
        if episode:
            self.closed += 1
            self.zero += int(
                episode.counted and not episode.emitted and not episode.urgent
            )

    def metrics(self):
        return {
            "closed_episodes": self.closed,
            "zero_cue_episodes": self.zero,
            "ever_attended_episodes": self.suppressed,
            "urgent_escalations": self.escalations,
            "baseline_cues": self.baseline,
            "sahaj_cues": self.actual,
            "cues_avoided": self.baseline - self.actual,
        }

    def update(
        self, idx, t, angle, ttc, gaze, observed_at=None, last_eye_closure=float("-inf")
    ):
        if ttc is None or ttc > 2.8:
            self.close(idx)
            return (
                ("TTC_UNAVAILABLE" if ttc is None and abs(angle) <= 42 else "CLEAR"),
                0.0,
                None,
            )
        if idx not in self.memory:
            self.memory[idx] = Attention()
            self.episodes += 1
        m = self.memory[idx]
        valid = (
            gaze["fallback_mode"] != "NO_FACE_FAILSAFE"
            and gaze["fused_gaze_deg"] is not None
            and not gaze.get("eyes_closed")
        )
        aligned = (
            valid and abs(angle - gaze["fused_gaze_deg"]) <= gaze["adaptive_cone_deg"]
        )
        sample_t = t if observed_at is None else min(t, observed_at)
        if (
            t - m.last_seen > 1.2
            or not valid
            or (m.last is not None and m.last <= last_eye_closure)
        ):
            m.dwell = 0.0
            m.aligned = False
        if aligned:
            if m.aligned and m.last is not None and 0 <= sample_t - m.last <= 0.5:
                m.dwell += min(0.1, sample_t - m.last) * 1000
            m.last_seen = sample_t
        m.last, m.aligned = sample_t, aligned
        urgent = ttc < 0.9
        last, was_urgent = self.shadow.get(idx, (float("-inf"), False))
        if t - last >= 1.5 or urgent and not was_urgent:
            self.baseline += 1
            self.shadow[idx] = t, urgent
        if aligned and m.dwell >= 250 - 1e-7 and not m.counted:
            self.suppressed += 1
            m.counted = True
        if urgent:
            if not m.urgent:
                self.escalations += 1
                m.urgent = True
            state = "HARD_FLOOR_OVERRIDE"
        elif aligned and m.dwell >= 250 - 1e-7:
            state = "SEEN_SILENT"
        else:
            state = "UNSEEN_ALERT"
        cmd = None
        last_audio, last_urgent = self.cooldowns.get(idx, (float("-inf"), False))
        if state != "SEEN_SILENT" and (
            t - last_audio >= 1.5 or urgent and not last_urgent
        ):
            self.actual += 1
            m.emitted = True
            cmd = {
                "ttc_sec": ttc,
                "event_id": next(EVENT_IDS),
                "track_id": idx,
                "pan": max(-1.0, min(1.0, angle / 30)),
                "message": "Watch Left"
                if angle < -5
                else "Watch Right"
                if angle > 5
                else "Watch Ahead",
                "urgent": urgent,
            }
            self.cooldowns[idx] = t, urgent
        return state, m.dwell, cmd
