from pathlib import Path

CLASS_ALIASES = {
    "person": "person",
    "bicycle": "bicycle",
    "car": "car",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "truck": "truck",
    "auto rickshaw": "auto_rickshaw",
    "autorickshaw": "auto_rickshaw",
    "tuk tuk": "auto_rickshaw",
}


class Tracker:
    def __init__(
        self,
        model_dir: Path,
        extra_classes: dict[str, str] | None = None,
        conf=0.1,
        imgsz=640,
        per_class=False,
    ):
        import numpy as np
        import supervision as sv
        from ultralytics import YOLO

        weights = model_dir / "yolo11n.pt"
        if not weights.is_file():
            raise FileNotFoundError("Run python scripts/download_models.py first.")
        self.conf = conf
        self.imgsz = imgsz
        self.per_class = per_class
        self.np = np
        self.model = YOLO(str(weights))
        self.classes = {}
        allowed = CLASS_ALIASES | (extra_classes or {})
        for idx, label in self.model.names.items():
            key = label.lower().replace("_", " ").replace("-", " ")
            if key in allowed:
                self.classes[idx] = allowed[key]
        self.sv = sv
        self.reset()

    def reset(self):
        if self.per_class:
            self.trackers = {
                cls_id: self.sv.ByteTrack(
                    track_activation_threshold=0.25,
                    lost_track_buffer=30,
                    minimum_matching_threshold=0.85,
                    frame_rate=30,
                    minimum_consecutive_frames=1,
                )
                for cls_id in self.classes
            }
            self._id_map = {}
            self._next_id = 1
        else:
            self.tracker = self.sv.ByteTrack()

    def detect(self, frame):
        result = self.model.predict(
            frame,
            classes=list(self.classes),
            conf=self.conf,
            imgsz=self.imgsz,
            verbose=False,
        )[0]
        dets = self.sv.Detections.from_ultralytics(result)
        if not self.per_class:
            objects = self.tracker.update_with_detections(dets)
            return [
                (int(idx), self.classes[int(label)], tuple(map(float, box)))
                for idx, label, box in zip(
                    objects.tracker_id, objects.class_id, objects.xyxy
                )
            ]
        tracked = []
        for cls_id, bt in self.trackers.items():
            if len(dets) > 0:
                mask = dets.class_id == cls_id
                sub = dets[mask]
            else:
                sub = self.sv.Detections.empty()
            if len(sub) > 0 and sub.confidence is not None:
                # Calibrate post-threshold confidences above supervision ByteTrack's
                # internal det_thresh (0.35) and unconfirmed fuse_score cliff (0.70)
                # so valid lower-confidence bikes and pedestrians stay tracked.
                sub.confidence = self.np.clip(
                    0.65 + 0.35 * sub.confidence, 0.0, 1.0
                ).astype(self.np.float32)
            objects = bt.update_with_detections(sub)
            cls_name = self.classes[cls_id]
            for tid, box in zip(objects.tracker_id, objects.xyxy):
                key = (cls_id, int(tid))
                gid = self._id_map.get(key)
                if gid is None:
                    gid = self._next_id
                    self._next_id += 1
                    self._id_map[key] = gid
                tracked.append((gid, cls_name, tuple(map(float, box))))
        return tracked
