from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_image_bytes(fmt: str = "JPEG", size=(640, 480), color=(120, 140, 200)) -> bytes:
    img = Image.new("RGB", size, color)
    # add some structure so JPEG encoding is non-trivial
    arr = np.array(img)
    arr[size[1] // 3: size[1] // 2, size[0] // 4: size[0] // 2] = (30, 30, 30)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
def jpeg_bytes() -> bytes:
    return make_image_bytes("JPEG")


@pytest.fixture
def png_bytes() -> bytes:
    return make_image_bytes("PNG")


class FakeBackend:
    """Stands in for YOLO inference in unit tests (no trained weights needed)."""
    name = "fake"

    def __init__(self, names, outputs):
        self.names = names
        self.outputs = outputs

    def __call__(self, image_bgr):
        return list(self.outputs)


@pytest.fixture
def fake_backend_cls():
    return FakeBackend


@pytest.fixture
def tmp_service(tmp_path):
    from src.claims.claim_service import ClaimService

    return ClaimService(db_path=tmp_path / "test.db", storage_dir=tmp_path / "storage", outputs_dir=tmp_path / "outputs")


@pytest.fixture
def model_cfg():
    from config import model_config

    cfg = dict(model_config())
    cfg["weights"] = "models/__definitely_missing__.pt"
    cfg["force_demo"] = False
    cfg["device"] = "cpu"
    return cfg
