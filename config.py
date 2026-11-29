"""Central application configuration.

All tunable values live here or in the YAML files under ``configs/`` and
``models/``. Environment variables (optionally loaded from a ``.env`` file)
override the defaults so nothing secret or machine-specific is hard-coded.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

try:  # python-dotenv is optional; the app works without a .env file.
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:  # pragma: no cover
    pass

BASE_DIR = Path(__file__).resolve().parent


def _env_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else (BASE_DIR / path)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Paths:
    base: Path = BASE_DIR
    configs: Path = BASE_DIR / "configs"
    models: Path = BASE_DIR / "models"
    data: Path = BASE_DIR / "data"
    assets: Path = BASE_DIR / "assets"
    sample_images: Path = BASE_DIR / "assets" / "sample_images"
    logo: Path = BASE_DIR / "assets" / "logo" / "logo.png"
    storage: Path = field(default_factory=lambda: _env_path("CDA_STORAGE_DIR", BASE_DIR / "storage"))
    outputs: Path = BASE_DIR / "outputs"
    logs: Path = BASE_DIR / "logs"

    @property
    def uploads(self) -> Path:
        return self.storage / "uploads"

    @property
    def database(self) -> Path:
        return _env_path("CDA_DB_PATH", self.storage / "claims.db")

    @property
    def annotated(self) -> Path:
        return self.outputs / "annotated"

    @property
    def reports(self) -> Path:
        return self.outputs / "reports"

    @property
    def temp(self) -> Path:
        return self.storage / "tmp"

    @property
    def model_config(self) -> Path:
        return self.models / "model_config.yaml"

    @property
    def severity_rules(self) -> Path:
        return _env_path("CDA_SEVERITY_RULES", self.configs / "severity_rules.yaml")

    @property
    def pricing(self) -> Path:
        return _env_path("CDA_PRICING_CONFIG", self.configs / "pricing.yaml")

    @property
    def dataset_yaml(self) -> Path:
        return self.data / "dataset.yaml"

    def ensure(self) -> None:
        for p in (self.storage, self.uploads, self.annotated, self.reports, self.temp, self.logs):
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class UploadLimits:
    allowed_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png")
    allowed_formats: tuple[str, ...] = ("JPEG", "PNG")
    max_file_mb: float = field(default_factory=lambda: _env_float("CDA_MAX_UPLOAD_MB", 10.0))
    max_files_per_claim: int = field(default_factory=lambda: _env_int("CDA_MAX_FILES", 10))
    min_side_px: int = 64
    max_side_px: int = 10000
    max_pixels: int = 60_000_000  # decompression-bomb guard

    @property
    def max_file_bytes(self) -> int:
        return int(self.max_file_mb * 1024 * 1024)


@dataclass(frozen=True)
class AppInfo:
    name: str = "AutoAssess AI"
    tagline: str = "Vehicle Damage Inspection & Preliminary Claim Assessment"
    company: str = field(default_factory=lambda: os.getenv("CDA_COMPANY_NAME", "AutoAssess AI — Academic Demonstration"))
    currency: str = "INR"


PATHS = Paths()
UPLOADS = UploadLimits()
APP = AppInfo()

CLAIM_STATUSES = ("Pending Review", "Under Review", "Approved", "Rejected")
FINAL_STATUSES = ("Approved", "Rejected")
SEVERITY_LEVELS = ("MINOR", "MODERATE", "SEVERE")
VEHICLE_VIEWS = ("Unknown", "Front", "Rear", "Left Side", "Right Side")


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file and return a dict (empty dict for an empty file)."""
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")
    return data


@lru_cache(maxsize=1)
def model_config() -> dict[str, Any]:
    cfg = load_yaml(PATHS.model_config)
    # Environment overrides for the most commonly changed values.
    if os.getenv("CDA_MODEL_PATH"):
        cfg["weights"] = os.getenv("CDA_MODEL_PATH")
    if os.getenv("CDA_CONF_THRESHOLD"):
        cfg["confidence_threshold"] = _env_float("CDA_CONF_THRESHOLD", cfg.get("confidence_threshold", 0.25))
    if os.getenv("CDA_DEVICE"):
        cfg["device"] = os.getenv("CDA_DEVICE")
    if os.getenv("CDA_FORCE_DEMO"):
        cfg["force_demo"] = os.getenv("CDA_FORCE_DEMO", "0").lower() in {"1", "true", "yes"}
    return cfg


def damage_classes() -> list[str]:
    return list(model_config().get("classes", []))


def resolve_project_path(value: str | os.PathLike[str]) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (BASE_DIR / path)
