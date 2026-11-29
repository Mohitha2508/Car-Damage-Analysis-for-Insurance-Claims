"""Headless smoke tests: every Streamlit page renders without exceptions,
both with an empty database and with demo-mode claims present."""
from __future__ import annotations

import pytest

PAGES = [
    "app_pages/1_Dashboard.py",
    "app_pages/2_New_Inspection.py",
    "app_pages/3_Damage_Analysis.py",
    "app_pages/4_Cost_Estimation.py",
    "app_pages/5_Claim_Management.py",
    "app_pages/6_Reports_Analytics.py",
]


@pytest.fixture
def isolated_paths(tmp_path, monkeypatch):
    """Point storage and outputs at a temp dir for the duration of the test."""
    import streamlit as st

    from config import PATHS

    monkeypatch.setattr(type(PATHS), "database", property(lambda self: tmp_path / "storage" / "claims.db"))
    object.__setattr__(PATHS, "storage", tmp_path / "storage")
    object.__setattr__(PATHS, "outputs", tmp_path / "outputs")
    monkeypatch.setenv("CDA_FORCE_DEMO", "1")
    st.cache_resource.clear()
    yield tmp_path
    from config import BASE_DIR

    object.__setattr__(PATHS, "storage", BASE_DIR / "storage")
    object.__setattr__(PATHS, "outputs", BASE_DIR / "outputs")
    st.cache_resource.clear()


def _run_all_pages():
    from streamlit.testing.v1 import AppTest

    from config import BASE_DIR

    at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    for page in PAGES:
        at.switch_page(page).run()
        assert not at.exception, f"{page}: {at.exception}"
    return at


def test_pages_render_with_empty_database(isolated_paths):
    _run_all_pages()


def test_pages_render_with_demo_claims(isolated_paths):
    from config import PATHS
    from scripts.seed_sample_data import seed
    from src.claims.claim_service import ClaimService

    service = ClaimService()
    assert service.db_path is None and str(PATHS.database).startswith(str(isolated_paths))
    assert seed(service, count=3) == 3
    at = _run_all_pages()
    # the claim-management page lists the seeded claims
    assert any("CLM-" in str(md.value) for md in at.markdown)
