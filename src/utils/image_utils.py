"""Image loading, conversion, resizing and saving helpers (OpenCV + Pillow)."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


class ImageLoadError(RuntimeError):
    """Raised when an image cannot be decoded."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pil_from_bytes(data: bytes) -> Image.Image:
    """Decode bytes into an RGB PIL image with EXIF orientation applied."""
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)
        return to_rgb(img)
    except Exception as exc:  # Pillow raises many exception types
        raise ImageLoadError(f"Could not decode image: {exc}") from exc


def to_rgb(img: Image.Image) -> Image.Image:
    """Convert any PIL mode (RGBA, P, L, CMYK...) to RGB, flattening alpha on white."""
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    return img.convert("RGB")


def pil_to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(to_rgb(img)), cv2.COLOR_RGB2BGR)


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def bgr_to_pil(img: np.ndarray) -> Image.Image:
    return Image.fromarray(bgr_to_rgb(img))


def load_bgr(path: str | Path) -> np.ndarray:
    """Load an image file as a BGR array, honouring EXIF orientation."""
    path = Path(path)
    if not path.is_file():
        raise ImageLoadError(f"Image not found: {path.name}")
    return pil_to_bgr(pil_from_bytes(path.read_bytes()))


def resize_max_side(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Downscale so the longest side is <= max_side. Returns (image, scale)."""
    h, w = img.shape[:2]
    longest = max(h, w)
    if max_side <= 0 or longest <= max_side:
        return img, 1.0
    scale = max_side / float(longest)
    resized = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return resized, scale


def save_bgr(img: np.ndarray, path: str | Path, quality: int = 92) -> Path:
    """Save a BGR image (JPEG/PNG chosen by extension). Refuses to overwrite."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise ImageLoadError(f"Could not encode image as {ext}")
    path.write_bytes(buf.tobytes())  # imencode+write handles non-ASCII Windows paths
    return path


def encode_jpeg(img: np.ndarray, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ImageLoadError("JPEG encoding failed")
    return buf.tobytes()


def thumbnail_bytes(path: str | Path, max_side: int = 900) -> bytes:
    """Return a JPEG thumbnail for display / PDF embedding."""
    img, _ = resize_max_side(load_bgr(path), max_side)
    return encode_jpeg(img, 85)
