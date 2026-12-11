import base64
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from math import atan2, degrees, hypot
from time import monotonic
from uuid import uuid4

import cv2
import numpy as np

from backend.tracking import Tracker

from .homography import FOOTPRINTS, contact, homography, project
from .max_pressure import pressures
from .pet_engine import PETEngine
from .virtual_lanes import cluster_lanes


class Engine3:
    def __init__(self, model_dir, config, on_pet):
        self.model_dir, self.on_pet = model_dir, on_pet
        self.tracker = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lanes")
        self.future = None
        self.configure(config)

    def configure(self, config):
        h = homography(config["image_points"], config["ground_points"])
        geo = (
            homography(config["image_points"], config["geo_points"])
            if config.get("geo_points")
            else None
        )
        self.config, self.h, self.geo = config, h, geo
        self.metric_to_geo = geo @ np.linalg.inv(h) if geo is not None else None
        xs = [p[0] for p in config["ground_points"]]
        ys = [p[1] for p in config["ground_points"]]
        zone_pts = [
            p
            for group in ("approaches", "exits")
            for poly in config.get(group, {}).values()
            for p in poly
        ]
        zxs = [p[0] for p in zone_pts]
        zys = [p[1] for p in zone_pts]
        self.roi_bounds = (
            min([min(xs) - 2.5, *zxs]),
            max([max(xs) + 4.0, *zxs]),
            min([min(ys) - 4.5, *zys]),
            max([max(ys) + 1.5, *zys]),
        )
        self.reset()

    def reset(self):
        if self.future:
            self.future.cancel()
        self.future = None
        self.next_cluster = 0.0
        self.paths, self.motion = OrderedDict(), {}
        self.headings = {}
        self.last_seen = {}
        self.evidence = OrderedDict()
        self.promoted_count = 0
        self.events = deque(maxlen=24)
        self.pet = PETEngine()
        self.lanes = []
        if self.tracker:
            self.tracker.reset()

    def frame(self, frame, t):
        if self.tracker is None:
            self.tracker = Tracker(
                self.model_dir, conf=0.16, imgsz=640, per_class=True, high_res=True
            )
        tracks, active = [], set()
        display = frame.copy()
        w, h = self.config["image_size"]
        for idx, cls, box in self.tracker.detect(frame):
            px, py = contact(box)
            pixel = px * w / frame.shape[1], py * h / frame.shape[0]
            try:
                x, y = project(self.h, pixel)
            except ValueError:
                continue
            min_x, max_x, min_y, max_y = self.roi_bounds
            if not (min_x <= x <= max_x and min_y <= y <= max_y):
                continue
            active.add(idx)
            self.last_seen[idx] = t
            history = self.motion.setdefault(idx, deque(maxlen=24))
            if history:
                x = 0.35 * x + 0.65 * history[-1][0]
                y = 0.35 * y + 0.65 * history[-1][1]
            history.append((x, y, t))
            while len(history) > 2 and t - history[1][2] > 0.5:
                history.popleft()
            dx, dy, dt = x - history[0][0], y - history[0][1], t - history[0][2]
            if hypot(dx, dy) >= 0.5:
                self.headings[idx] = degrees(atan2(dy, dx))
            elif idx not in self.headings and idx in self.paths and len(self.paths[idx]) >= 2:
                px0, py0 = self.paths[idx][-1]
                for ax, ay in reversed(self.paths[idx]):
                    if hypot(px0 - ax, py0 - ay) >= 0.5:
                        self.headings[idx] = degrees(atan2(py0 - ay, px0 - ax))
                        break
            heading = self.headings.get(idx, 0.0)
            length, width = FOOTPRINTS[cls]
            tracks.append(
                {
                    "track_id": idx,
                    "cls": cls,
                    "bbox": box,
                    "x_m": x,
                    "y_m": y,
                    "heading_deg": heading,
                    "speed_mps": hypot(dx, dy) / dt if dt > 0 else 0.0,
                    "footprint_l_m": length,
                    "footprint_w_m": width,
                }
            )
            if cls != "person":
                path = self.paths.setdefault(idx, deque(maxlen=400))
                self.paths.move_to_end(idx)
                if not path or hypot(x - path[-1][0], y - path[-1][1]) >= 0.25:
                    path.append((x, y))
            a, b, c, d = map(int, box)
            cv2.rectangle(display, (a, b), (c, d), (220, 180, 70), 1)
            cv2.circle(display, (int(px), int(py)), 3, (163, 229, 0), -1)
            cv2.putText(
                display,
                f"{cls} #{idx}",
                (a, max(14, b - 3)),
                0,
                0.45,
                (230, 235, 245),
                1,
            )
        for idx in list(self.motion):
            if idx not in active and (
                t - self.last_seen.get(idx, t) > 0.5 or t < self.last_seen.get(idx, t)
            ):
                self.motion.pop(idx, None)
                self.headings.pop(idx, None)
                self.last_seen.pop(idx, None)
        while len(self.paths) > max(200, len(active)):
            self.paths.popitem(last=False)
        if self.future and self.future.done():
            self.lanes, self.future = self.future.result(), None
        if self.future is None and monotonic() >= self.next_cluster:
            paths = [list(p) for p in list(self.paths.values())[-200:]]
            self.future = self.pool.submit(cluster_lanes, paths)
            self.next_cluster = monotonic() + 2
        observations = [
            v | {"heading_known": v["track_id"] in self.headings} for v in tracks
        ]
        if observations:
            ok, jpeg = cv2.imencode(
                ".jpg", cv2.resize(display, (640, 360)), [cv2.IMWRITE_JPEG_QUALITY, 65]
            )
            if ok:
                snapshot = (t, jpeg.tobytes())
                for obs in observations:
                    obs["snapshot"] = snapshot
        for event in self.pet.update(observations, t):
            frames = event.pop("_frames", None)
            eid = uuid4().hex
            event.update(
                event_id=eid,
                verified=bool(
                    self.config.get("scale_verified")
                    and self.config.get("timing_verified")
                ),
            )
            if frames is not None:
                first, second = frames
                self.evidence[eid] = (dict(event), first, second)
                if len(self.evidence) > 24:
                    self.evidence.popitem(last=False)
            self.promoted_count += 1
            if self.metric_to_geo is not None:
                try:
                    event["lat"], event["lng"] = project(
                        self.metric_to_geo, (event["x_m"], event["y_m"])
                    )
                except ValueError:
                    pass
            self.events.append(event)
            self.on_pet(dict(event))
        return display, {
            "promoted_count": self.promoted_count,
            "unverified_candidates": self.pet.unverified_candidates,
            "timestamp": t,
            "tracks": tracks,
            "lanes": self.lanes,
            "pet_events": list(self.events),
            "phases": pressures(self.config, tracks),
            "junction": self.config,
        }

    def replay(self, eid):
        item = self.evidence.get(eid)
        if item is None:
            return None
        event, *frames = item
        return {
            "event": event,
            "frames": [
                {
                    "timestamp": t,
                    "image": "data:image/jpeg;base64,"
                    + base64.b64encode(image).decode("ascii"),
                }
                for t, image in frames
            ],
        }

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
