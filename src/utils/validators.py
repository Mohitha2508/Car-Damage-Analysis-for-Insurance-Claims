"""Input validation: uploaded images, form fields, file names and paths."""
from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from config import UPLOADS, UploadLimits

REGISTRATION_RE = re.compile(r"^[A-Z0-9][A-Z0-9 \-]{2,14}$")
CLAIM_ID_RE = re.compile(r"^CLM-\d{8}-[0-9A-F]{6}$")


class ValidationError(ValueError):
    """Raised when user input fails validation."""


@dataclass
class ImageValidationResult:
    ok: bool
    filename: str
    errors: list[str] = field(default_factory=list)
    width: int | None = None
    height: int | None = None
    image_format: str | None = None
    size_bytes: int = 0

    @property
    def message(self) -> str:
        return "; ".join(self.errors) if self.errors else "Valid image"


def validate_image_bytes(data: bytes, filename: str, limits: UploadLimits = UPLOADS) -> ImageValidationResult:
    """Validate extension, size and the actual decoded image content.

    The extension alone is never trusted: the bytes are decoded by Pillow,
    verified for integrity and their real format must be JPEG or PNG.
    """
    result = ImageValidationResult(ok=False, filename=filename, size_bytes=len(data or b""))
    ext = Path(filename or "").suffix.lower()
    if ext not in limits.allowed_extensions:
        result.errors.append(f"Unsupported file type '{ext or 'none'}'. Allowed: JPG, JPEG, PNG.")
        return result
    if not data:
        result.errors.append("File is empty.")
        return result
    if len(data) > limits.max_file_bytes:
        result.errors.append(f"File is {len(data) / 1_048_576:.1f} MB; the limit is {limits.max_file_mb:.0f} MB.")
        return result

    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()  # detects truncated / corrupted files
        with Image.open(io.BytesIO(data)) as img:
            fmt = img.format
            width, height = img.size
            if width * height > limits.max_pixels:
                result.errors.append(f"Image is too large ({width}x{height} pixels).")
                return result
            img.load()  # fully decode to catch truncated pixel data
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        result.errors.append(f"File is not a readable image or is corrupted ({exc.__class__.__name__}).")
        return result

    result.width, result.height, result.image_format = width, height, fmt
    if fmt not in limits.allowed_formats:
        result.errors.append(f"Image content is {fmt}, not JPEG/PNG (extension does not match content).")
    if min(width, height) < limits.min_side_px:
        result.errors.append(f"Image is too small ({width}x{height}); minimum side is {limits.min_side_px}px.")
    if max(width, height) > limits.max_side_px:
        result.errors.append(f"Image side exceeds {limits.max_side_px}px.")
    result.ok = not result.errors
    return result


def sanitize_filename(name: str, max_length: int = 80) -> str:
    """Return a filesystem-safe version of a user-supplied file name.

    Strips directory components, control characters and anything outside a
    conservative allow-list. Never returns an empty string.
    """
    name = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode("ascii")
    name = name.replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""
    stem = stem.strip("._-")[: max(1, max_length - len(ext) - 1)] or "file"
    return f"{stem}.{ext.lower()}" if ext else stem


def safe_join(base: Path, *parts: str) -> Path:
    """Join path parts under ``base`` and refuse anything escaping it."""
    base_resolved = Path(base).resolve()
    candidate = base_resolved.joinpath(*parts).resolve()
    if candidate != base_resolved and base_resolved not in candidate.parents:
        raise ValidationError("Refusing a path outside the storage directory.")
    return candidate


def normalize_registration(value: str | None) -> str | None:
    """Validate an optional vehicle registration number (e.g. 'TN 09 AB 1234')."""
    if value is None or not value.strip():
        return None
    cleaned = re.sub(r"\s+", " ", value.strip().upper())
    if not REGISTRATION_RE.match(cleaned):
        raise ValidationError("Registration number may only contain letters, digits, spaces and hyphens (3-15 characters).")
    return cleaned


def clean_text(value: str | None, max_length: int = 200, field_name: str = "Field") -> str | None:
    """Trim free text, drop control characters and enforce a length limit."""
    if value is None:
        return None
    value = "".join(ch for ch in value if ch == "\n" or unicodedata.category(ch)[0] != "C").strip()
    if not value:
        return None
    if len(value) > max_length:
        raise ValidationError(f"{field_name} must be at most {max_length} characters.")
    return value


def validate_year(value: int | str | None) -> int | None:
    if value in (None, "", 0):
        return None
    try:
        year = int(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError("Manufacturing year must be a number.") from exc
    if not 1950 <= year <= 2100:
        raise ValidationError("Manufacturing year must be between 1950 and 2100.")
    return year


def is_valid_claim_id(value: str) -> bool:
    return bool(CLAIM_ID_RE.match(value or ""))
