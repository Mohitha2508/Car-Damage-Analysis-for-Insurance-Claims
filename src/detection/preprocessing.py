"""Image preprocessing before detection.

Steps: decode bytes -> apply EXIF orientation -> flatten alpha / convert to RGB
-> convert to BGR (OpenCV order) -> downscale to a working resolution to bound
memory use. YOLO letterboxing to the network input size is done by the model
runtime itself, so it is not duplicated here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.utils.image_utils import pil_from_bytes, pil_to_bgr, resize_max_side, sha256_bytes


@dataclass
class PreparedImage:
    working_bgr: np.ndarray        # image used for detection & annotation
    original_width: int
    original_height: int
    scale: float                   # working = original * scale
    sha256: str                    # hash of the ORIGINAL uploaded bytes

    @property
    def width(self) -> int:
        return int(self.working_bgr.shape[1])

    @property
    def height(self) -> int:
        return int(self.working_bgr.shape[0])


def prepare_image(data: bytes, max_working_side: int = 1920) -> PreparedImage:
    pil = pil_from_bytes(data)
    original_w, original_h = pil.size
    bgr = pil_to_bgr(pil)
    working, scale = resize_max_side(bgr, max_working_side)
    return PreparedImage(
        working_bgr=np.ascontiguousarray(working),
        original_width=original_w,
        original_height=original_h,
        scale=scale,
        sha256=sha256_bytes(data),
    )
