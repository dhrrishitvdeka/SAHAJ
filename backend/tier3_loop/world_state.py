import json
from collections import deque
from copy import deepcopy
from threading import Lock
from time import time

from backend.engine2_fairness.friction import FrictionToken
from backend.schemas import PETEvent


class WorldState:
    def __init__(self, capacity=500):
        self.lock = Lock()
        self.rev = 0
        self.hotspots = deque(maxlen=capacity)
        self.tokens = deque(maxlen=capacity)
        self.ledger = deque(maxlen=capacity)
        self.credited = {}
        self.generation = 0
        self.score = 50

    def add_pet(self, junction, clip, event):
        data = PETEvent.model_validate(event).model_dump(mode="json", exclude_none=True)
        with self.lock:
            self.rev += 1
            self.hotspots.append(
                dict(
                    id=self.rev,
                    junction=junction,
                    clip=clip,
                    received_at=time(),
                    **data,
                )
            )

    def add_friction(self, source: str, token: bytes):
        if len(token) > 500:
            raise ValueError("Friction tokens may contain at most 500 bytes")
        structured = token.lstrip().startswith(b"{")
        if structured:
            FrictionToken.model_validate_json(token)
        with self.lock:
            self.rev += 1
            if structured:
                self._append_wire(token, "token coordinates")
                return
            self.tokens.append(
                {
                    "id": self.rev,
                    "source": source,
                    "legacy_bytes": list(token),
                    "received_at": time(),
                }
            )

    def _append_wire(self, raw, location_source):
        item = {
            "id": self.rev,
            "token": json.loads(raw),
            "payload_bytes": len(raw),
            "raw_json": raw.decode(),
            "location_source": location_source,
            "received_at": time(),
        }
        self.tokens.append(item)
        return deepcopy(item)

    def token_wire(self, token_id):
        with self.lock:
            return next(
                (
                    r["raw_json"].encode("utf-8")
                    for r in self.tokens
                    if r["id"] == token_id and "raw_json" in r
                ),
                None,
            )

    def complete_event(
        self,
        generation,
        event_id,
        receipt,
        verdict,
        token,
        source_id=None,
        trigger_ts=None,
    ):
        raw = token.wire() if token else None
        with self.lock:
            if generation != self.generation:
                return None
            if source_id is not None:
                episodes = self.credited.setdefault(source_id, [])
                for original_ts, original_id in episodes:
                    if abs(trigger_ts - original_ts) <= 3:
                        return {"duplicate_of": original_id}
                if verdict.verdict != "INSUFFICIENT_EVIDENCE":
                    episodes.append((trigger_ts, event_id))
            self.rev += 1
            self.score = max(0, min(100, self.score + verdict.defensive_skill_delta))
            self.ledger.append(
                {
                    "event_id": event_id,
                    "receipt_sha256": receipt,
                    "badge": "+Defensive Skill"
                    if token
                    else "Evidence review"
                    if verdict.verdict == "INSUFFICIENT_EVIDENCE"
                    else "Post-trip coaching",
                    "delta": verdict.defensive_skill_delta,
                    "score": self.score,
                    "note": verdict.coaching_note,
                    "inference_mode": verdict.inference_mode,
                    "verdict": verdict.verdict,
                }
            )
            if raw:
                return self._append_wire(raw, "demo road anchor")

    def reset_demo(self):
        with self.lock:
            self.rev += 1
            self.credited.clear()
            self.generation += 1
            self.score = 50
            self.tokens.clear()
            self.hotspots.clear()
            self.ledger.clear()

    def reset_clip(self, junction, clip):
        with self.lock:
            retained = [
                h
                for h in self.hotspots
                if (h["junction"], h["clip"]) != (junction, clip)
            ]
            if len(retained) != len(self.hotspots):
                self.hotspots.clear()
                self.hotspots.extend(retained)
                self.rev += 1

    def snapshot(self):
        with self.lock:
            return deepcopy(
                {
                    "version": self.rev,
                    "hotspots": list(self.hotspots),
                    "friction_tokens": list(self.tokens),
                    "phyd_ledger": list(self.ledger),
                    "skill_score": self.score,
                    "discount_tier": "10% illustrative"
                    if self.score >= 80
                    else "5% illustrative"
                    if self.score >= 65
                    else "Base",
                }
            )
