"""Reusable UI building blocks."""
from __future__ import annotations

from html import escape
from typing import Any

import streamlit as st

from src.assessment.cost_estimator import format_money
from src.ui.state import active_claim, get_detector, get_service, set_active_claim
from src.ui.theme import SEVERITY_COLORS, STATUS_COLORS


def page_header(title: str, subtitle: str, eyebrow: str = "") -> None:
    st.markdown(
        f"""<div class="cda-header"><div>
        {f'<div class="cda-eyebrow">{escape(eyebrow)}</div>' if eyebrow else ''}
        <h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div></div>""",
        unsafe_allow_html=True,
    )


def kpi(label: str, value: str, hint: str = "", accent: str = "#1D6FD8") -> None:
    st.markdown(
        f"""<div class="cda-kpi"><div class="bar" style="background:{accent}"></div>
        <div class="label">{escape(label)}</div><div class="value">{escape(value)}</div>
        <div class="hint">{escape(hint)}</div></div>""",
        unsafe_allow_html=True,
    )


def badge(text: str, color: str) -> str:
    return (f'<span class="cda-badge" style="color:{color};background:{color}14;border-color:{color}40">'
            f"{escape(text)}</span>")


def severity_badge(level: str | None) -> str:
    level = level or "NONE"
    return badge(level, SEVERITY_COLORS.get(level, "#7A8594"))


def status_badge(status: str) -> str:
    return badge(status, STATUS_COLORS.get(status, "#7A8594"))


def banner(text: str, kind: str = "info", icon: str = "ℹ️") -> None:
    st.markdown(f'<div class="cda-banner {kind}"><span>{icon}</span><div>{text}</div></div>', unsafe_allow_html=True)


def demo_banner_if_needed(detection_mode: str | None = None) -> None:
    """Show the demo banner for a demo claim, or for the current detector."""
    demo = detection_mode == "demo" if detection_mode else get_detector().is_demo
    if demo:
        banner("<b>Demonstration mode.</b> Trained damage-detection weights are not loaded, so bounding boxes are "
               "<b>simulated</b> to demonstrate the workflow. They are not AI predictions and no confidence scores are shown.",
               "demo", "🧪")


def empty_state(icon: str, title: str, text: str) -> None:
    st.markdown(f'<div class="cda-empty"><div class="icon">{icon}</div><h3>{escape(title)}</h3>'
                f'<div>{escape(text)}</div></div>', unsafe_allow_html=True)


def money(value: float | None, symbol: str | None = "₹") -> str:
    return format_money(float(value or 0), symbol or "₹")


def claim_label(row: dict[str, Any]) -> str:
    reg = row.get("registration_number") or "no reg."
    date = (row.get("created_at") or "")[:16].replace("T", " ")
    sample = " · SAMPLE" if row.get("is_sample") else ""
    return f"{row['claim_id']} · {reg} · {date}{sample}"


def claim_selector(key: str, label: str = "Inspection") -> str | None:
    """Select a claim, defaulting to the active one; keeps the choice across pages."""
    rows = get_service().list_claims(limit=300)
    if not rows:
        return None
    ids = [r["claim_id"] for r in rows]
    labels = {r["claim_id"]: claim_label(r) for r in rows}
    current = active_claim()
    index = ids.index(current) if current in ids else 0
    chosen = st.selectbox(label, ids, index=index, format_func=lambda cid: labels.get(cid, cid), key=key)
    if chosen != current:
        set_active_claim(chosen)
    return chosen


def no_claims_state() -> None:
    with st.container(border=True):
        empty_state("📭", "No inspections yet", "Create a new vehicle inspection to see results here.")
        c = st.columns([1, 1, 1])
        with c[1]:
            if st.button("Start a new inspection", type="primary", width="stretch"):
                st.switch_page("app_pages/2_New_Inspection.py")
