"""AutoAssess AI — Streamlit entry point.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from config import APP, PATHS  # noqa: E402

st.set_page_config(
    page_title=APP.name,
    page_icon=str(PATHS.base / "assets" / "logo" / "favicon.png") if (PATHS.base / "assets" / "logo" / "favicon.png").is_file() else "🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.ui.state import active_claim, current_reviewer, get_detector, get_service  # noqa: E402
from src.ui.theme import inject_css  # noqa: E402

inject_css()

pages = {
    "Overview": [
        st.Page("app_pages/1_Dashboard.py", title="Dashboard", icon=":material/space_dashboard:", default=True),
    ],
    "Inspection": [
        st.Page("app_pages/2_New_Inspection.py", title="New Inspection", icon=":material/add_a_photo:"),
        st.Page("app_pages/3_Damage_Analysis.py", title="Damage Analysis", icon=":material/center_focus_strong:"),
        st.Page("app_pages/4_Cost_Estimation.py", title="Cost Estimation", icon=":material/request_quote:"),
    ],
    "Claims": [
        st.Page("app_pages/5_Claim_Management.py", title="Claim Management", icon=":material/fact_check:"),
        st.Page("app_pages/6_Reports_Analytics.py", title="Reports & Analytics", icon=":material/monitoring:"),
    ],
}
nav = st.navigation(pages)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    logo = PATHS.logo
    cols = st.columns([1, 3], vertical_alignment="center")
    if logo.is_file():
        cols[0].image(str(logo), width=46)
    cols[1].markdown(f"<div style='font-weight:700;font-size:1.08rem;color:#fff'>{APP.name}</div>"
                     "<div style='font-size:.72rem;color:#9FB3CC'>Vehicle damage assessment</div>", unsafe_allow_html=True)

try:
    detector = get_detector()
    get_service()
except Exception as exc:  # never show a blank page
    st.error(f"The application could not start: {exc}")
    st.stop()

with st.sidebar:
    s = detector.status
    if detector.is_demo:
        mode_html = "<b>🧪 Demo mode</b><br/><span style='color:#F4D58D'>Simulated detections — no trained weights loaded.</span>"
    else:
        mode_html = f"<b>🟢 Model loaded</b><br/>{Path(s.weights_path).name} · {s.backend}"
    device = f"GPU · {s.gpu_name}" if s.device.startswith("cuda") and s.gpu_name else "CPU"
    st.markdown(f"<div class='cda-side-card'>{mode_html}<br/><span style='color:#9FB3CC'>Device:</span> {device}</div>",
                unsafe_allow_html=True)
    session_box = st.empty()
    st.markdown("<div style='font-size:.7rem;color:#8DA9C4;margin-top:14px;line-height:1.45'>Preliminary AI-assisted assessments only. "
                "All claim decisions are made by authorised human reviewers.</div>", unsafe_allow_html=True)


def render_session_box() -> None:
    html = ""
    if active_claim():
        html += f"<div class='cda-side-card'><span style='color:#9FB3CC'>Active inspection</span><br/><b>{active_claim()}</b></div>"
    reviewer = current_reviewer()
    if reviewer:
        html += f"<div class='cda-side-card'><span style='color:#9FB3CC'>Signed in reviewer</span><br/><b>{reviewer.display_name}</b></div>"
    session_box.markdown(html, unsafe_allow_html=True)


render_session_box()   # state before the page runs (kept if the page stops early)
nav.run()
render_session_box()   # refreshed with any selection the page made
