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
        self, model_dir: Path, extra_classes: dict[str, str] | None = None, conf=0.1
    ):
        import supervision as sv

        from ultralytics import YOLO

        weights = model_dir / "yolo11n.pt"
        if not weights.is_file():
            raise FileNotFoundError("Run python scripts/download_models.py first.")
        self.conf = conf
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
        self.tracker = self.sv.ByteTrack()

    def detect(self, frame):
        result = self.model.predict(
            frame, classes=list(self.classes), conf=self.conf, verbose=False
        )[0]
        objects = self.tracker.update_with_detections(
            self.sv.Detections.from_ultralytics(result)
        )
        return [
            (int(idx), self.classes[int(label)], tuple(map(float, box)))
            for idx, label, box in zip(
                objects.tracker_id, objects.class_id, objects.xyxy
            )
        ]
