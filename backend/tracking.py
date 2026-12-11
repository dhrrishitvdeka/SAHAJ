import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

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


def _openvino_devices() -> set[str]:
    try:
        import openvino as ov

        return set(ov.Core().available_devices)
    except Exception:
        return set()


def _exported_imgsz(model_path: Path, default: int) -> int:
    meta = model_path / "metadata.yaml"
    if not meta.is_file():
        return default
    try:
        text = meta.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"imgsz:\s*\n\s*-\s*(\d+)", text)
        if m:
            return int(m.group(1))
        m = re.search(r"imgsz:\s*\[(\d+)", text)
        if m:
            return int(m.group(1))
    except OSError:
        pass
    return default


def _exported_names(model_path: Path) -> dict[int, str] | None:
    meta = model_path / "metadata.yaml"
    if not meta.is_file():
        return None
    try:
        import yaml

        data = yaml.safe_load(meta.read_text(encoding="utf-8", errors="ignore"))
        names = data.get("names") if isinstance(data, dict) else None
        if isinstance(names, dict) and names:
            return {int(k): str(v) for k, v in names.items()}
    except Exception:
        pass
    return None


def _resolve_weights(
    model_dir: Path, imgsz: int, high_res: bool
) -> tuple[Path, int, str | None]:
    env_dev = os.environ.get("SAHAJ_DEVICE") or None
    env_model = (
        os.environ.get("SAHAJ_E3_MODEL") if high_res else None
    ) or os.environ.get("SAHAJ_MODEL")
    if env_model:
        candidate = Path(env_model)
        if not candidate.is_absolute():
            candidate = model_dir / candidate
        if candidate.exists():
            is_ov = candidate.is_dir() and any(candidate.glob("*.xml"))
            resolved_sz = _exported_imgsz(candidate, imgsz) if is_ov else imgsz
            if is_ov and env_dev is None:
                devs = _openvino_devices()
                env_dev = "intel:gpu" if ("GPU" in devs and "int8" not in candidate.name.lower()) else "intel:cpu"
            return candidate, resolved_sz, env_dev

    devs = _openvino_devices()
    if "GPU" in devs:
        preferred = (
            ("yolo11s_fp16_960_openvino_model", "yolo11s_fp16_640_openvino_model")
            if high_res
            else ("yolo11s_fp16_640_openvino_model",)
        )
        for name in preferred:
            cand = model_dir / name
            if cand.is_dir() and any(cand.glob("*.xml")):
                return cand, _exported_imgsz(cand, imgsz), env_dev or "intel:gpu"
    if "CPU" in devs:
        cand = model_dir / "yolo11s_int8_640_openvino_model"
        if cand.is_dir() and any(cand.glob("*.xml")):
            return cand, _exported_imgsz(cand, imgsz), env_dev or "intel:cpu"

    weights = model_dir / "yolo11n.pt"
    if not weights.is_file():
        raise FileNotFoundError("Run python scripts/download_models.py first.")
    return weights, imgsz, env_dev


class Tracker:
    def __init__(
        self,
        model_dir: Path,
        extra_classes: dict[str, str] | None = None,
        conf=0.1,
        imgsz=640,
        per_class=False,
        high_res=False,
    ):
        import numpy as np
        import supervision as sv
        from ultralytics import YOLO

        weights, resolved_sz, device = _resolve_weights(model_dir, imgsz, high_res)
        self.conf = conf
        self.imgsz = resolved_sz
        self.device = device
        self.per_class = per_class
        self.np = np
        logger.info("Loading detector %s (imgsz=%s, device=%s)", weights.name, self.imgsz, self.device or "default")
        self.model = YOLO(str(weights), task="detect")
        raw_names = _exported_names(weights) if weights.is_dir() else None
        if raw_names is None:
            raw_names = self.model.names
        self.classes = {}
        allowed = CLASS_ALIASES | (extra_classes or {})
        for idx, label in raw_names.items():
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
        predict_kwargs = {
            "classes": list(self.classes),
            "conf": self.conf,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if self.device is not None:
            predict_kwargs["device"] = self.device
        result = self.model.predict(frame, **predict_kwargs)[0]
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
