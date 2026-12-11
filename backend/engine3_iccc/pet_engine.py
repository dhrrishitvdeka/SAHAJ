from collections import defaultdict, deque
from dataclasses import dataclass, field
from itertools import combinations
from math import floor, hypot

from .virtual_lanes import angle_diff


@dataclass
class Visit:
    idx: int
    cls: str
    enter: float
    heading: float
    cell: tuple[int, int]
    heading_known: bool
    exit: float | None = None
    crossed_in: bool = False
    crossed_out: bool = False
    snapshot: object = None
    candidates: list = field(default_factory=list)


def cell_crossings(start, end):
    """Yield the fraction and destination cell at each crossed grid boundary."""
    cell = [floor(v) for v in start]
    target = tuple(floor(v) for v in end)
    # Near-horizon projections and ID jumps can span implausibly many cells.
    if sum(abs(a - b) for a, b in zip(cell, target)) > 256:
        yield 1.0, target
        return
    changes = defaultdict(list)
    for axis, (a, b) in enumerate(zip(cell, target)):
        step = 1 if b > a else -1
        for dest in range(a + step, b + step, step):
            boundary = dest if step > 0 else dest + 1
            fraction = (boundary - start[axis]) / (end[axis] - start[axis])
            changes[round(fraction, 12)].append((axis, dest))
    for fraction, axes in sorted(changes.items()):
        for axis, dest in axes:
            cell[axis] = dest
        yield fraction, tuple(cell)


class PETEngine:
    def __init__(self):
        self.active = {}
        self.previous = {}
        self.history = defaultdict(deque)
        self.pairs = {}
        self.associated = {}
        self.unverified_candidates = 0

    def enter(self, idx, v, cell, stamp, position):
        cls, heading = v["cls"], v["heading_deg"]
        known = v.get("heading_known", True)
        self.active[idx] = Visit(idx, cls, stamp, heading, cell, known)
        visit = self.active[idx]
        visit.crossed_in = idx in self.previous
        visit.snapshot = v.get("snapshot")
        for other in reversed(self.history.get(cell, ())):
            gap = round(stamp - other.exit, 9)
            pair = tuple(sorted((idx, other.idx)))
            if (
                idx == other.idx
                or (cls == "person" and other.cls == "person")
                or stamp - self.pairs.get(pair, float("-inf")) < 5
                or not 0.05 <= gap < 1.5
            ):
                continue
            delta = angle_diff(heading, other.heading)
            if {cls, other.cls}.isdisjoint({"person", "bicycle"}) and (
                not known or not other.heading_known or delta <= 25
            ):
                continue
            if not (other.crossed_in and other.crossed_out and visit.crossed_in):
                self.unverified_candidates += 1
                continue
            if self.associated.get(pair, (0, 0.0))[0] >= 3:
                continue
            visit.candidates.append(
                (
                    {
                        "cell": cell,
                        "exit_a": other.exit,
                        "track_ids": [other.idx, idx],
                        "classes": [other.cls, cls],
                        "timestamp": stamp,
                        "x_m": position[0],
                        "y_m": position[1],
                        "pet_sec": gap,
                        "delta_psi_deg": delta,
                    },
                    other.snapshot,
                    visit.snapshot,
                )
            )

    def update(self, tracks, t):
        associated = {
            pair: (cnt, last_t)
            for pair, (cnt, last_t) in self.associated.items()
            if cnt >= 3 and t - last_t <= 2.0
        }
        for a, b in combinations(tracks, 2):
            classes = {a["cls"], b["cls"]}
            if "person" not in classes or classes.isdisjoint({"motorcycle", "bicycle"}):
                continue
            va, vb = a.get("speed_mps", 0), b.get("speed_mps", 0)
            if (
                vb > 0
                and 0.6 <= va / vb <= 1.6
                and hypot(a["x_m"] - b["x_m"], a["y_m"] - b["y_m"]) < 1.3
                and angle_diff(a["heading_deg"], b["heading_deg"]) <= 25
            ):
                pair = tuple(sorted((a["track_id"], b["track_id"])))
                prev_cnt = self.associated.get(pair, (0, t))[0]
                associated[pair] = (prev_cnt + 1, t)
        self.associated = associated
        current = {}
        transitions = []
        for v in tracks:
            idx = v["track_id"]
            end = v["x_m"], v["y_m"]
            current[idx] = t, end
            if idx not in self.previous:
                transitions.append((t, idx, tuple(map(floor, end)), end, v))
                continue
            previous_t, start = self.previous[idx]
            for fraction, cell in cell_crossings(start, end):
                stamp = previous_t + fraction * (t - previous_t)
                point = tuple(a + fraction * (b - a) for a, b in zip(start, end))
                transitions.append((stamp, idx, cell, point, v))
        for idx in self.previous.keys() - current.keys():
            transitions.append((t, idx, None, None, None))

        events = []
        # Process all agents on one timeline. Input track order cannot change PET.
        for stamp, idx, cell, point, v in sorted(
            transitions, key=lambda change: (change[0], change[1])
        ):
            old = self.active.pop(idx, None)
            if old:
                old.exit = stamp
                if v is not None:
                    old.crossed_out = True
                    old.snapshot = v.get("snapshot")
                    for event, first, second in old.candidates:
                        pair = tuple(sorted(event["track_ids"]))
                        if (
                            event["timestamp"] - self.pairs.get(pair, float("-inf")) < 5
                            or associated.get(pair, (0, 0.0))[0] >= 3
                        ):
                            continue
                        self.pairs[pair] = event["timestamp"]
                        if first is not None and second is not None:
                            event["_frames"] = first, second
                        events.append(event)
                else:
                    self.unverified_candidates += len(old.candidates)
                old.candidates.clear()
                if v is not None:
                    old.heading = v["heading_deg"]
                    old.heading_known = v.get("heading_known", True)
                self.history[old.cell].append(old)
            if cell is not None:
                self.enter(idx, v, cell, stamp, point)
        for v in tracks:
            visit = self.active[v["track_id"]]
            visit.heading = v["heading_deg"]
            visit.heading_known = v.get("heading_known", True)
        self.previous = current
        for cell, past in list(self.history.items()):
            while past and t - past[0].exit >= 1.5:
                past.popleft()
            if not past:
                del self.history[cell]
        self.pairs = {pair: last for pair, last in self.pairs.items() if t - last < 5}
        return events
