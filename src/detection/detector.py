"""YOLOv5 vehicle-damage detector with a transparent demo mode.

Operating modes
---------------
* ``model`` - real inference with trained damage-detection weights.
* ``demo``  - weights unavailable/invalid. Deterministic *simulated* boxes are
  produced so the rest of the workflow can be demonstrated. Demo detections
  carry ``confidence=None`` and ``source="demo"`` and are labelled everywhere.

The detector never substitutes a generic COCO-pretrained model: checkpoints
whose class names look like COCO classes are rejected.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from config import PATHS, model_config, resolve_project_path
from src.utils.logger import get_logger

log = get_logger("detector")

MODE_MODEL = "model"
MODE_DEMO = "demo"

COCO_MARKERS = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "dog", "cat", "horse", "umbrella", "bottle",
}

DEMO_ANNOTATIONS_FILE = PATHS.sample_images / "demo_annotations.json"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class Detection:
    class_name: str
    bbox: tuple[int, int, int, int]       # x1, y1, x2, y2 in working-image pixels
    confidence: float | None              # None for demo (simulated) detections
    class_id: int | None = None
    raw_class_name: str | None = None     # name as reported by the model
    source: str = MODE_MODEL
    relative_area: float = 0.0            # bbox area / image area

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["bbox"] = [int(v) for v in self.bbox]
        return d


@dataclass
class DetectionResult:
    detections: list[Detection]
    image_width: int
    image_height: int
    mode: str
    model_name: str
    device: str
    inference_ms: float
    warnings: list[str] = field(default_factory=list)

    @property
    def is_demo(self) -> bool:
        return self.mode == MODE_DEMO

    def to_dict(self) -> dict[str, Any]:
        return {
            "detections": [d.to_dict() for d in self.detections],
            "image_width": self.image_width,
            "image_height": self.image_height,
            "mode": self.mode,
            "model_name": self.model_name,
            "device": self.device,
            "inference_ms": round(self.inference_ms, 2),
            "num_detections": len(self.detections),
            "warnings": list(self.warnings),
        }


@dataclass
class DetectorStatus:
    mode: str
    reason: str
    weights_path: str
    backend: str | None = None
    device: str = "cpu"
    class_names: list[str] = field(default_factory=list)
    cuda_available: bool = False
    gpu_name: str | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _norm(name: str) -> str:
    return " ".join(str(name).replace("_", " ").replace("-", " ").lower().split())


def build_class_mapper(classes: list[str], aliases: dict[str, str] | None):
    lookup = {_norm(c): c for c in classes}
    for k, v in (aliases or {}).items():
        lookup[_norm(k)] = v

    def mapper(raw: str) -> str:
        return lookup.get(_norm(raw), str(raw).replace("_", " ").title())

    return mapper


def looks_like_coco(names: list[str]) -> bool:
    normalized = {_norm(n) for n in names}
    return len(names) >= 80 or len(normalized & COCO_MARKERS) >= 4


def resolve_device(requested: str | None) -> tuple[str, bool, str | None, list[str]]:
    """Return (device, cuda_available, gpu_name, warnings). Never assumes a GPU."""
    warnings: list[str] = []
    try:
        import torch

        cuda = bool(torch.cuda.is_available())
        gpu = torch.cuda.get_device_name(0) if cuda else None
    except Exception:  # torch missing or broken
        cuda, gpu = False, None
    requested = (requested or "auto").strip().lower()
    if requested == "auto":
        return ("cuda:0" if cuda else "cpu"), cuda, gpu, warnings
    if requested.startswith("cuda") and not cuda:
        warnings.append("CUDA was requested but is not available; falling back to CPU.")
        return "cpu", cuda, gpu, warnings
    return requested, cuda, gpu, warnings


def _clip_box(box, w: int, h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (float(v) for v in box)
    x1, x2 = sorted((max(0.0, min(x1, w - 1)), max(0.0, min(x2, w - 1))))
    y1, y2 = sorted((max(0.0, min(y1, h - 1)), max(0.0, min(y2, h - 1))))
    return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))


def _relative_area(box, w: int, h: int) -> float:
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1) / float(max(1, w * h))


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
class _UltralyticsBackend:
    name = "ultralytics"

    def __init__(self, weights: Path, device: str, cfg: dict[str, Any]):
        os.environ.setdefault("YOLO_OFFLINE", "True")
        from ultralytics import YOLO  # imported lazily: heavy dependency

        try:  # opt out of ultralytics usage analytics (no external calls)
            from ultralytics import settings

            if settings.get("sync", False):
                settings.update({"sync": False})
        except Exception:
            pass
        self.model = YOLO(str(weights), task="detect")
        self.device = device
        self.cfg = cfg
        self.names = [self.model.names[i] for i in sorted(self.model.names)]

    def __call__(self, image_bgr: np.ndarray) -> list[tuple[list[float], float, int]]:
        import torch

        with torch.inference_mode():
            results = self.model.predict(
                source=image_bgr,
                imgsz=int(self.cfg.get("image_size", 640)),
                conf=float(self.cfg.get("confidence_threshold", 0.25)),
                iou=float(self.cfg.get("iou_threshold", 0.45)),
                max_det=int(self.cfg.get("max_detections", 50)),
                device=self.device,
                half=bool(self.cfg.get("half_precision", True)) and self.device.startswith("cuda"),
                verbose=False,
            )
        out = []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return out
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        for b, c, k in zip(xyxy, conf, cls):
            out.append((b.tolist(), float(c), int(k)))
        return out


class _YOLOv5HubBackend:
    """Classic github.com/ultralytics/yolov5 checkpoints loaded through torch.hub."""

    name = "yolov5_hub"

    def __init__(self, weights: Path, device: str, cfg: dict[str, Any]):
        import torch

        repo_dir = (cfg.get("yolov5_repo_dir") or "").strip()
        if repo_dir:
            self.model = torch.hub.load(str(resolve_project_path(repo_dir)), "custom", path=str(weights), source="local", device=device)
        else:
            self.model = torch.hub.load("ultralytics/yolov5", "custom", path=str(weights), device=device, trust_repo=True)
        self.model.conf = float(cfg.get("confidence_threshold", 0.25))
        self.model.iou = float(cfg.get("iou_threshold", 0.45))
        self.model.max_det = int(cfg.get("max_detections", 50))
        self.imgsz = int(cfg.get("image_size", 640))
        names = self.model.names
        self.names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)

    def __call__(self, image_bgr: np.ndarray) -> list[tuple[list[float], float, int]]:
        import torch

        rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
        with torch.inference_mode():
            pred = self.model(rgb, size=self.imgsz).xyxy[0].cpu().numpy()
        return [(row[:4].tolist(), float(row[4]), int(row[5])) for row in pred]


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------
class DamageDetector:
    """Loads weights once and runs inference (or transparent demo simulation)."""

    def __init__(self, cfg: dict[str, Any] | None = None, backend: Any | None = None):
        self.cfg = dict(cfg or model_config())
        self.classes: list[str] = list(self.cfg.get("classes", []))
        self.colors = self.cfg.get("class_colors", {})
        self._map = build_class_mapper(self.classes, self.cfg.get("class_aliases"))
        weights = resolve_project_path(self.cfg.get("weights", "models/best.pt"))
        device, cuda, gpu, dev_warn = resolve_device(self.cfg.get("device"))
        self.status = DetectorStatus(mode=MODE_DEMO, reason="", weights_path=str(weights), device=device, cuda_available=cuda, gpu_name=gpu)
        self._warnings = list(dev_warn)
        self._backend = backend

        if backend is not None:  # injected backend (tests / custom runtimes)
            self._activate_backend(backend)
        elif self.cfg.get("force_demo"):
            self.status.reason = "Demo mode forced by configuration (force_demo / CDA_FORCE_DEMO)."
        elif not weights.is_file():
            self.status.reason = f"Trained weights not found at '{self._display(weights)}'. Train a model (scripts/train.py) or copy best.pt there."
        else:
            self._load(weights, device)
        log.info("Detector mode=%s backend=%s device=%s reason=%s", self.status.mode, self.status.backend, self.status.device, self.status.reason)

    # -- loading -------------------------------------------------------------
    @staticmethod
    def _display(path: Path) -> str:
        try:
            return str(path.relative_to(PATHS.base))
        except ValueError:
            return path.name

    def _load(self, weights: Path, device: str) -> None:
        choice = (self.cfg.get("backend") or "auto").lower()
        order = {"ultralytics": [_UltralyticsBackend], "yolov5_hub": [_YOLOv5HubBackend]}.get(choice, [_UltralyticsBackend, _YOLOv5HubBackend])
        errors = []
        for cls in order:
            try:
                self._activate_backend(cls(weights, device, self.cfg))
                return
            except Exception as exc:  # try the next loader
                errors.append(f"{cls.name}: {exc.__class__.__name__}: {str(exc)[:200]}")
                log.warning("Backend %s failed: %s", cls.name, exc)
        self._backend = None
        self.status.mode = MODE_DEMO
        self.status.reason = "Could not load weights - " + " | ".join(errors)

    def _activate_backend(self, backend: Any) -> None:
        names = list(getattr(backend, "names", []))
        if looks_like_coco(names):
            self._backend = None
            self.status.mode = MODE_DEMO
            self.status.reason = (
                "The configured weights look like a generic COCO-pretrained model (classes such as "
                "'person', 'car', 'truck'). It cannot detect vehicle damage and was NOT used."
            )
            return
        self._backend = backend
        self.status.mode = MODE_MODEL
        self.status.backend = getattr(backend, "name", "custom")
        self.status.class_names = [self._map(n) for n in names]
        self.status.reason = "Trained damage-detection weights loaded."

    # -- inference -------------------------------------------------------------
    @property
    def mode(self) -> str:
        return self.status.mode

    @property
    def is_demo(self) -> bool:
        return self.status.mode == MODE_DEMO

    def predict(self, image_bgr: np.ndarray, image_key: str | None = None) -> DetectionResult:
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("predict() expects an HxWx3 BGR image array")
        h, w = image_bgr.shape[:2]
        start = time.perf_counter()
        warnings = list(self._warnings)
        if self._backend is not None:
            raw = self._backend(image_bgr)
            names = getattr(self._backend, "names", [])
            detections = []
            for box, conf, cls_id in raw:
                raw_name = names[cls_id] if 0 <= cls_id < len(names) else str(cls_id)
                bbox = _clip_box(box, w, h)
                if bbox[2] - bbox[0] < 2 or bbox[3] - bbox[1] < 2:
                    continue
                detections.append(Detection(
                    class_name=self._map(raw_name), bbox=bbox, confidence=round(float(conf), 4), class_id=int(cls_id),
                    raw_class_name=str(raw_name), source=MODE_MODEL, relative_area=round(_relative_area(bbox, w, h), 5),
                ))
            mode, model_name = MODE_MODEL, Path(self.status.weights_path).name
        else:
            detections = simulate_detections(w, h, image_key or _array_key(image_bgr), self.classes)
            mode, model_name = MODE_DEMO, "demo-simulator"
            warnings.append("Demo mode: detections are simulated for demonstration and are NOT AI predictions.")
        elapsed = (time.perf_counter() - start) * 1000
        return DetectionResult(detections, w, h, mode, model_name, self.status.device, elapsed, warnings)


# ---------------------------------------------------------------------------
# Demo-mode simulation
# ---------------------------------------------------------------------------
def _array_key(image: np.ndarray) -> str:
    import hashlib

    small = image[:: max(1, image.shape[0] // 64), :: max(1, image.shape[1] // 64)]
    return hashlib.sha256(small.tobytes()).hexdigest()


def _load_demo_annotations() -> dict[str, list[dict[str, Any]]]:
    try:
        return json.loads(DEMO_ANNOTATIONS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def simulate_detections(w: int, h: int, key: str, classes: list[str]) -> list[Detection]:
    """Deterministic simulated detections for DEMO MODE ONLY.

    Bundled sample images have hand-placed boxes (demo_annotations.json, keyed
    by the SHA-256 of the file). Any other image gets pseudo-random boxes
    seeded by its hash, so the same photo always yields the same demo output.
    """
    detections: list[Detection] = []
    known = _load_demo_annotations().get(key)
    if known is not None:
        for item in known:
            nx1, ny1, nx2, ny2 = item["bbox_norm"]
            bbox = _clip_box((nx1 * w, ny1 * h, nx2 * w, ny2 * h), w, h)
            detections.append(Detection(item["class_name"], bbox, None, None, item["class_name"], MODE_DEMO, round(_relative_area(bbox, w, h), 5)))
        return detections

    rng = np.random.default_rng(int(key[:15], 16))
    if rng.random() < 0.12 or not classes:  # occasional "no damage" demo outcome
        return detections
    for _ in range(int(rng.integers(1, 4))):
        bw, bh = rng.uniform(0.08, 0.30) * w, rng.uniform(0.08, 0.28) * h
        cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.35, 0.8) * h
        bbox = _clip_box((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), w, h)
        name = classes[int(rng.integers(0, len(classes)))]
        detections.append(Detection(name, bbox, None, None, name, MODE_DEMO, round(_relative_area(bbox, w, h), 5)))
    return detections
