"""AI damage analysis: original vs annotated photos, detections and severity reasoning."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui.components import (banner, claim_selector, demo_banner_if_needed, empty_state, kpi, no_claims_state,
                               page_header, severity_badge, status_badge)
from src.ui.state import get_service

page_header("AI Damage Analysis", "Detected damage regions, confidence and the reasoning behind each preliminary severity.", "Inspection")

service = get_service()
claim_id = claim_selector("analysis_claim")
if not claim_id:
    no_claims_state()
    st.stop()
claim = service.get_claim(claim_id)
if claim is None:
    st.error("This claim no longer exists.")
    st.stop()

demo = claim["detection_mode"] == "demo"
demo_banner_if_needed(claim["detection_mode"])
damages = [d for i in claim["inspections"] for d in i["damages"]]

c = st.columns(4)
with c[0]:
    kpi("Photos analysed", str(len(claim["inspections"])), "per-photo results below", "#0B2545")
with c[1]:
    kpi("Damaged regions", str(len(damages)), "simulated (demo)" if demo else "model detections", "#1D6FD8")
with c[2]:
    kpi("Preliminary severity", claim.get("overall_severity") or "NONE", "requires human verification", "#E08600")
with c[3]:
    confs = [d["confidence"] for d in damages if d.get("confidence") is not None]
    kpi("Mean confidence", f"{sum(confs) / len(confs) * 100:.0f}%" if confs else "n/a",
        "model certainty that damage is present" if confs else "only shown for real model inference", "#5AA9E6")

st.write("")
with st.container(border=True):
    st.markdown(f'<div class="cda-section-title">Assessment summary &nbsp; {status_badge(claim["status"])} '
                f'{severity_badge(claim.get("overall_severity"))}</div>', unsafe_allow_html=True)
    st.write(claim.get("ai_summary") or "")
    for r in claim.get("severity_reasons") or []:
        st.markdown(f"<div class='cda-reason'>• {r}</div>", unsafe_allow_html=True)

view_mode = st.segmented_control("Display", ["Side by side", "Annotated only", "Original only"], default="Side by side")

for insp in claim["inspections"]:
    with st.container(border=True):
        model_txt = "simulated demo detections" if insp["inference_mode"] == "demo" else \
            f"model {insp.get('model_name')} on {insp.get('device')} · {insp.get('inference_ms') or 0:.0f} ms"
        st.markdown(f'<div class="cda-section-title">Photo {insp["image_index"]} · {insp.get("original_filename")}</div>'
                    f'<div class="cda-muted" style="margin:-6px 0 10px 0">View: {insp.get("photo_view") or "Unknown"} · '
                    f'{insp["width"]}×{insp["height"]} analysed (original {insp["original_width"]}×{insp["original_height"]}) · {model_txt}</div>',
                    unsafe_allow_html=True)
        try:
            original = service.original_path(insp["stored_path"])
            annotated = service.annotated_path(insp["annotated_path"])
        except Exception:
            st.error("Image files for this inspection are unavailable.")
            continue
        if view_mode == "Side by side" or view_mode is None:
            ic = st.columns(2)
            ic[0].image(str(original), caption="Original photograph", width="stretch")
            ic[1].image(str(annotated), caption="Annotated damage regions", width="stretch")
        elif view_mode == "Annotated only":
            st.image(str(annotated), caption="Annotated damage regions", width="stretch")
        else:
            st.image(str(original), caption="Original photograph", width="stretch")

        if not insp["damages"]:
            empty_state("✅", "No damage detected in this photo",
                        "No region exceeded the confidence threshold. This does not guarantee the vehicle is undamaged — "
                        "a human assessor should still confirm.")
            continue

        table = pd.DataFrame([{
            "#": d["region_index"],
            "Damage type": d["class_name"],
            "Confidence": f"{d['confidence'] * 100:.1f}%" if d.get("confidence") is not None else "— (demo)",
            "Bounding box (x1, y1, x2, y2)": f"{d['x1']}, {d['y1']}, {d['x2']}, {d['y2']}",
            "Area of photo": f"{(d.get('relative_area') or 0) * 100:.1f}%",
            "Inferred component": d.get("component"),
            "Severity": d["severity"],
            "Score": d.get("severity_score"),
        } for d in insp["damages"]])
        st.dataframe(table, hide_index=True, width="stretch")

        for d in insp["damages"]:
            flag = " · ⚠️ low confidence" if d.get("low_confidence") else ""
            with st.expander(f"#{d['region_index']} {d['class_name']} — {d['severity']} (why?){flag}"):
                st.markdown(f"{severity_badge(d['severity'])} &nbsp; score **{d.get('severity_score')}** · "
                            f"component: **{d.get('component')}** <span class='cda-muted'>({d.get('component_basis')})</span>",
                            unsafe_allow_html=True)
                for r in d.get("severity_reasons", []):
                    st.markdown(f"<div class='cda-reason'>• {r}</div>", unsafe_allow_html=True)

banner("Detection confidence measures how certain the model is that damage is <b>present</b>; it is not a measure of how "
       "<b>severe</b> the damage is. Severity is a rule-based preliminary estimate (see configs/severity_rules.yaml) "
       "and must be verified by a human assessor.", "info", "ℹ️")
c = st.columns([1, 1, 2])
if c[0].button("Go to cost estimate", type="primary", width="stretch"):
    st.switch_page("app_pages/4_Cost_Estimation.py")
if c[1].button("Manage this claim", width="stretch"):
    st.switch_page("app_pages/5_Claim_Management.py")
