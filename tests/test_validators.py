import io

import pytest
from PIL import Image

from config import UploadLimits
from src.utils.validators import (ValidationError, clean_text, is_valid_claim_id, normalize_registration, safe_join,
                                  sanitize_filename, validate_image_bytes, validate_year)
from tests.conftest import make_image_bytes


def test_valid_jpeg_and_png(jpeg_bytes, png_bytes):
    r = validate_image_bytes(jpeg_bytes, "car.jpg")
    assert r.ok and r.image_format == "JPEG" and (r.width, r.height) == (640, 480)
    assert validate_image_bytes(png_bytes, "car.PNG").ok
    assert validate_image_bytes(jpeg_bytes, "car.jpeg").ok


def test_rejects_unsupported_extension(jpeg_bytes):
    r = validate_image_bytes(jpeg_bytes, "car.gif")
    assert not r.ok and "Unsupported file type" in r.message
    assert not validate_image_bytes(jpeg_bytes, "noextension").ok


def test_rejects_corrupted_and_non_image_bytes(jpeg_bytes):
    assert not validate_image_bytes(b"this is not an image", "fake.jpg").ok
    truncated = jpeg_bytes[: len(jpeg_bytes) // 3]
    assert not validate_image_bytes(truncated, "truncated.jpg").ok
    assert not validate_image_bytes(b"", "empty.png").ok


def test_rejects_content_that_is_not_jpeg_or_png():
    buf = io.BytesIO()
    Image.new("RGB", (200, 200), (10, 20, 30)).save(buf, format="GIF")
    r = validate_image_bytes(buf.getvalue(), "disguised.png")
    assert not r.ok and "not JPEG/PNG" in r.message


def test_rejects_oversized_file_and_tiny_image(jpeg_bytes):
    limits = UploadLimits(max_file_mb=0.001)
    assert "limit" in validate_image_bytes(jpeg_bytes, "big.jpg", limits).message
    tiny = make_image_bytes("PNG", size=(20, 20))
    assert "too small" in validate_image_bytes(tiny, "tiny.png").message


def test_sanitize_filename_strips_paths_and_unsafe_chars():
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("C:\\Users\\x\\My Car (1).JPG") == "My_Car_1.jpg"
    assert sanitize_filename("<script>.png") == "script.png"
    assert sanitize_filename("") == "file"
    assert len(sanitize_filename("a" * 300 + ".jpg")) <= 80


def test_safe_join_blocks_traversal(tmp_path):
    assert safe_join(tmp_path, "claims", "a.jpg").parent == (tmp_path / "claims").resolve()
    with pytest.raises(ValidationError):
        safe_join(tmp_path, "..", "outside.txt")
    with pytest.raises(ValidationError):
        safe_join(tmp_path, "sub/../../escape")


def test_registration_and_text_validation():
    assert normalize_registration("  tn 09   ab 1234 ") == "TN 09 AB 1234"
    assert normalize_registration("") is None
    with pytest.raises(ValidationError):
        normalize_registration("DROP TABLE;")
    assert clean_text("  hello\x00 ") == "hello"
    with pytest.raises(ValidationError):
        clean_text("x" * 11, max_length=10)
    assert validate_year(0) is None and validate_year("2021") == 2021
    with pytest.raises(ValidationError):
        validate_year(1800)


def test_claim_id_format():
    assert is_valid_claim_id("CLM-20261128-A1B2C3")
    assert not is_valid_claim_id("CLM-2026-XYZ")
