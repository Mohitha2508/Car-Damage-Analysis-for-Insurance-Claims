import numpy as np
import pytest

from src.detection.annotation import draw_detections, format_label
from src.detection.detector import MODE_DEMO, MODE_MODEL, DamageDetector, looks_like_coco, resolve_device
from src.detection.preprocessing import prepare_image
from tests.conftest import make_image_bytes

IMG = np.full((480, 640, 3), 128, np.uint8)
DAMAGE_NAMES = ["scratch", "dent", "crack", "lamp broken", "glass shatter", "bumper damage", "paint damage", "collision damage"]


def test_demo_mode_when_weights_missing(model_cfg):
    det = DamageDetector(model_cfg)
    assert det.mode == MODE_DEMO and det.is_demo
    assert "not found" in det.status.reason


def test_demo_output_is_deterministic_and_marked(model_cfg):
    det = DamageDetector(model_cfg)
    a = det.predict(IMG, image_key="ab" * 32)
    b = det.predict(IMG, image_key="ab" * 32)
    assert a.to_dict()["detections"] == b.to_dict()["detections"]
    assert a.is_demo and a.model_name == "demo-simulator"
    for d in a.detections:
        assert d.confidence is None and d.source == MODE_DEMO  # never fake confidences
    assert any("NOT AI predictions" in w for w in a.warnings)


def test_model_output_format_with_mocked_inference(model_cfg, fake_backend_cls):
    backend = fake_backend_cls(DAMAGE_NAMES, [([10, 20, 110, 220], 0.91, 1), ([300, 100, 700, 600], 0.42, 3)])
    det = DamageDetector(model_cfg, backend=backend)
    assert det.mode == MODE_MODEL
    result = det.predict(IMG).to_dict()
    assert set(result) >= {"detections", "image_width", "image_height", "mode", "model_name", "device", "inference_ms", "num_detections"}
    assert result["num_detections"] == 2 and result["mode"] == "model"
    first, second = result["detections"]
    assert first["class_name"] == "Dent" and first["confidence"] == pytest.approx(0.91) and first["bbox"] == [10, 20, 110, 220]
    assert first["relative_area"] == pytest.approx(100 * 200 / (640 * 480), rel=1e-3)
    # alias mapping and clipping to image bounds
    assert second["class_name"] == "Broken Headlight" and second["raw_class_name"] == "lamp broken"
    assert second["bbox"][2] <= 639 and second["bbox"][3] <= 479


def test_empty_detection_result(model_cfg, fake_backend_cls):
    det = DamageDetector(model_cfg, backend=fake_backend_cls(DAMAGE_NAMES, []))
    result = det.predict(IMG)
    assert result.detections == [] and result.to_dict()["num_detections"] == 0 and not result.is_demo


def test_coco_model_is_refused(model_cfg, fake_backend_cls):
    coco = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck"] + [f"c{i}" for i in range(72)]
    assert looks_like_coco(coco)
    det = DamageDetector(model_cfg, backend=fake_backend_cls(coco, [([0, 0, 10, 10], 0.9, 2)]))
    assert det.is_demo and "COCO" in det.status.reason
    assert all(d.source == MODE_DEMO for d in det.predict(IMG, image_key="cd" * 32).detections)


def test_invalid_image_array_raises(model_cfg):
    with pytest.raises(ValueError):
        DamageDetector(model_cfg).predict(np.zeros((10, 10), np.uint8))


def test_cpu_fallback_when_cuda_unavailable(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    device, cuda, _, warnings = resolve_device("cuda:0")
    assert device == "cpu" and not cuda and warnings
    assert resolve_device("auto")[0] == "cpu"


def test_preprocessing_downscales_and_hashes():
    data = make_image_bytes("PNG", size=(3000, 1500))
    prep = prepare_image(data, max_working_side=1000)
    assert (prep.width, prep.height) == (1000, 500) and prep.original_width == 3000
    assert len(prep.sha256) == 64 and prep.working_bgr.dtype == np.uint8


def test_annotation_does_not_modify_input():
    src = IMG.copy()
    dets = [{"bbox": [10, 10, 200, 200], "class_name": "Dent", "confidence": 0.8}]
    out = draw_detections(src, dets, {"Dent": [255, 0, 0]}, ["MODERATE"])
    assert np.array_equal(src, IMG) and not np.array_equal(out, IMG)
    assert format_label("Dent", 0.876, "MINOR", 1) == "#1 | Dent | 88% | MINOR"
    assert "demo" in format_label("Dent", None)
