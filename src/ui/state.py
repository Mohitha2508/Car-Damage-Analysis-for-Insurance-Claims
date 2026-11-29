"""Cached shared resources and session-state helpers for the Streamlit pages."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import PATHS, model_config, resolve_project_path
from src.claims.claim_service import ClaimService
from src.detection.detector import DamageDetector

ACTIVE_CLAIM = "active_claim_id"
REVIEWER = "reviewer"


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


@st.cache_resource(show_spinner="Loading damage-detection model…")
def _load_detector(_config_mtime: float, _weights_mtime: float) -> DamageDetector:
    model_config.cache_clear()
    return DamageDetector()


def get_detector() -> DamageDetector:
    """Load the model once; reload only if the config or weights file changes."""
    weights = resolve_project_path(model_config().get("weights", "models/best.pt"))
    return _load_detector(_mtime(PATHS.model_config), _mtime(weights))


@st.cache_resource
def get_service() -> ClaimService:
    PATHS.ensure()
    return ClaimService()


def set_active_claim(claim_id: str | None) -> None:
    st.session_state[ACTIVE_CLAIM] = claim_id


def active_claim() -> str | None:
    return st.session_state.get(ACTIVE_CLAIM)


def current_reviewer():
    return st.session_state.get(REVIEWER)
