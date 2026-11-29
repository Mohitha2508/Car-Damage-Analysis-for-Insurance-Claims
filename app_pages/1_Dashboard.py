"""Dashboard: portfolio KPIs, distributions and recent inspections."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui.components import (banner, claim_label, demo_banner_if_needed, kpi, money, no_claims_state, page_header,
                               severity_badge, status_badge)
from src.ui.state import get_service, set_active_claim
from src.ui.theme import CHART_SEQUENCE, SEVERITY_COLORS

page_header("Inspection Dashboard", "Portfolio overview of AI-assisted vehicle inspections and claim review progress.", "Overview")
demo_banner_if_needed()

service = get_service()
top = st.columns([3, 1])
include_sample = top[1].toggle("Include sample data", value=True, help="Sample records are illustrative and clearly marked.")

claims = pd.DataFrame(service.list_claims(include_sample=include_sample, limit=5000))
if claims.empty:
    no_claims_state()
    with st.expander("Load illustrative sample data for a demonstration"):
        st.caption("Creates a handful of claims from the bundled synthetic sample images in demo mode. "
                   "They are flagged as SAMPLE everywhere and can be hidden with the toggle above.")
        if st.button("Create sample records"):
            from scripts.seed_sample_data import seed

            with st.spinner("Creating sample records…"):
                n = seed(service)
            st.success(f"Created {n} sample claims.")
            st.rerun()
    st.stop()

if claims["is_sample"].any():
    banner(f"{int(claims['is_sample'].sum())} of {len(claims)} records are <b>sample data</b> created for demonstration.", "info", "🏷️")

dets = pd.DataFrame(service.repo.list_detections(include_sample=include_sample))
claims["created_at"] = pd.to_datetime(claims["created_at"])
pending = int((claims["status"] == "Pending Review").sum())
under = int((claims["status"] == "Under Review").sum())
reviewed = int(claims["status"].isin(["Approved", "Rejected"]).sum())
total_cost = float(claims["estimated_total"].sum())

c = st.columns(5)
with c[0]:
    kpi("Total inspections", f"{len(claims):,}", f"{int(claims['num_images'].sum())} photos analysed", "#0B2545")
with c[1]:
    kpi("Detected damages", f"{int(claims['num_damages'].sum()):,}", f"{(claims['num_damages'] > 0).sum()} claims with damage", "#1D6FD8")
with c[2]:
    kpi("Pending review", f"{pending:,}", f"{under} currently under review", "#B7791F")
with c[3]:
    kpi("Reviewed claims", f"{reviewed:,}", "approved or rejected by a human", "#2E7D32")
with c[4]:
    kpi("Est. repair cost", money(total_cost).split(".")[0], "illustrative, incl. tax", "#5AA9E6")

st.write("")
left, mid, right = st.columns([1, 1.25, 1.35])
with left:
    with st.container(border=True):
        st.markdown('<div class="cda-section-title">Damage severity</div>', unsafe_allow_html=True)
        if dets.empty:
            st.caption("No damage regions recorded yet.")
        else:
            sev = dets["severity"].value_counts().reindex(["MINOR", "MODERATE", "SEVERE"]).fillna(0).reset_index()
            sev.columns = ["Severity", "Regions"]
            fig = px.pie(sev, names="Severity", values="Regions", hole=0.62, color="Severity", color_discrete_map=SEVERITY_COLORS)
            fig.update_traces(textinfo="percent", sort=False)
            fig.update_layout(height=290, showlegend=True, legend=dict(orientation="h", y=-0.1, x=0.5, xanchor="center"))
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
with mid:
    with st.container(border=True):
        st.markdown('<div class="cda-section-title">Damage categories</div>', unsafe_allow_html=True)
        if dets.empty:
            st.caption("No damage regions recorded yet.")
        else:
            cat = dets["class_name"].value_counts().sort_values().reset_index()
            cat.columns = ["Damage type", "Regions"]
            fig = px.bar(cat, x="Regions", y="Damage type", orientation="h", text="Regions", color_discrete_sequence=[CHART_SEQUENCE[1]])
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_layout(height=290, yaxis_title=None, xaxis_title=None)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
with right:
    with st.container(border=True):
        st.markdown('<div class="cda-section-title">Monthly inspections</div>', unsafe_allow_html=True)
        monthly = claims.assign(month=claims["created_at"].dt.to_period("M").dt.to_timestamp()) \
            .groupby(["month", "status"]).size().reset_index(name="Inspections")
        fig = px.bar(monthly, x="month", y="Inspections", color="status",
                     color_discrete_map={"Pending Review": "#E3B35E", "Under Review": "#5AA9E6", "Approved": "#2E7D32", "Rejected": "#C62828"})
        fig.update_layout(height=290, xaxis_title=None, legend_title=None, bargap=0.35)
        fig.update_xaxes(dtick="M1", tickformat="%b %Y")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

with st.container(border=True):
    st.markdown('<div class="cda-section-title">Recent inspections</div>', unsafe_allow_html=True)
    recent = claims.head(8)
    header = st.columns([2.3, 1.6, 1.1, 1.2, 1.2, 1.3, 0.9])
    for col, h in zip(header, ["Claim", "Vehicle", "Damages", "Severity", "Status", "Estimate", ""]):
        col.markdown(f"<span class='cda-muted'><b>{h}</b></span>", unsafe_allow_html=True)
    for _, r in recent.iterrows():
        row = st.columns([2.3, 1.6, 1.1, 1.2, 1.2, 1.3, 0.9], vertical_alignment="center")
        tag = " <span class='cda-badge' style='background:#EEF2F7;color:#5B6573'>SAMPLE</span>" if r["is_sample"] else ""
        mode = " <span class='cda-badge' style='background:#FFF6E0;color:#6B4A00'>DEMO</span>" if r["detection_mode"] == "demo" else ""
        row[0].markdown(f"**{r['claim_id']}**{tag}{mode}<br/><span class='cda-muted'>{r['created_at']:%d %b %Y, %H:%M}</span>", unsafe_allow_html=True)
        vehicle = " ".join(x for x in [r.get("manufacturer"), r.get("model")] if isinstance(x, str)) or "—"
        row[1].markdown(f"{vehicle}<br/><span class='cda-muted'>{r.get('registration_number') or 'no registration'}</span>", unsafe_allow_html=True)
        row[2].markdown(f"{int(r['num_damages'])} region(s)")
        row[3].markdown(severity_badge(r["overall_severity"]), unsafe_allow_html=True)
        row[4].markdown(status_badge(r["status"]), unsafe_allow_html=True)
        row[5].markdown(money(r["estimated_total"], r.get("currency_symbol")))
        if row[6].button("Open", key=f"open_{r['claim_id']}"):
            set_active_claim(r["claim_id"])
            st.switch_page("app_pages/3_Damage_Analysis.py")
