"""Reports & analytics: trends, severity, categories, cost statistics, exports, model evaluation."""
from __future__ import annotations

import json
from datetime import date, timedelta

import pandas as pd
import plotly.express as px
import streamlit as st

from config import PATHS
from src.ui.components import banner, kpi, money, no_claims_state, page_header
from src.ui.state import get_service
from src.ui.theme import CHART_SEQUENCE, SEVERITY_COLORS, STATUS_COLORS

page_header("Reports & Analytics", "Inspection trends, damage statistics and estimated claim cost analysis.", "Claims")
service = get_service()

f = st.columns([1.6, 1, 1, 2])
dates = f[0].date_input("Date range", value=(date.today() - timedelta(days=365), date.today()), format="DD/MM/YYYY")
granularity = f[1].selectbox("Trend by", ["Week", "Month", "Day"])
include_sample = f[2].toggle("Sample data", value=True)
d_from, d_to = (dates if isinstance(dates, tuple) and len(dates) == 2 else (None, None))

claims = pd.DataFrame(service.list_claims(date_from=d_from.isoformat() if d_from else None,
                                          date_to=d_to.isoformat() if d_to else None, include_sample=include_sample, limit=10000))
if claims.empty:
    no_claims_state()
    st.stop()
claims["created_at"] = pd.to_datetime(claims["created_at"])
dets = pd.DataFrame(service.repo.list_detections(include_sample=include_sample))
if not dets.empty:
    dets = dets[dets["claim_id"].isin(claims["claim_id"])]
    dets["created_at"] = pd.to_datetime(dets["created_at"])
if claims["is_sample"].any():
    banner("Statistics include <b>sample data</b>. Turn off “Sample data” to analyse real inspections only.", "info", "🏷️")
if (claims["detection_mode"] == "demo").any():
    banner(f"{int((claims['detection_mode'] == 'demo').sum())} claim(s) were analysed in <b>demo mode</b> with simulated detections; "
           "their damage statistics do not reflect model performance.", "demo", "🧪")

totals = claims["estimated_total"]
damaged = claims[claims["num_damages"] > 0]
c = st.columns(4)
with c[0]:
    kpi("Inspections", f"{len(claims):,}", f"{len(damaged)} with detected damage", "#0B2545")
with c[1]:
    kpi("Average estimate", money(damaged["estimated_total"].mean() if len(damaged) else 0).split(".")[0], "claims with damage", "#1D6FD8")
with c[2]:
    kpi("Median estimate", money(damaged["estimated_total"].median() if len(damaged) else 0).split(".")[0], "claims with damage", "#5AA9E6")
with c[3]:
    kpi("Highest estimate", money(totals.max()).split(".")[0], "illustrative, incl. tax", "#E08600")

st.write("")
freq = {"Day": "D", "Week": "W-MON", "Month": "MS"}[granularity]
with st.container(border=True):
    st.markdown('<div class="cda-section-title">Inspection trend</div>', unsafe_allow_html=True)
    trend = claims.set_index("created_at").resample(freq).agg(inspections=("claim_id", "count"), cost=("estimated_total", "sum")).reset_index()
    fig = px.bar(trend, x="created_at", y="inspections", color_discrete_sequence=[CHART_SEQUENCE[1]])
    fig.update_layout(height=280, xaxis_title=None, yaxis_title="Inspections")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

a, b = st.columns(2)
with a:
    with st.container(border=True):
        st.markdown('<div class="cda-section-title">Severity distribution over time</div>', unsafe_allow_html=True)
        if dets.empty:
            st.caption("No detections in range.")
        else:
            sev = dets.assign(period=dets["created_at"].dt.to_period("M").dt.to_timestamp()).groupby(["period", "severity"]).size().reset_index(name="regions")
            fig = px.bar(sev, x="period", y="regions", color="severity", color_discrete_map=SEVERITY_COLORS,
                         category_orders={"severity": ["MINOR", "MODERATE", "SEVERE"]})
            fig.update_layout(height=300, xaxis_title=None, legend_title=None)
            fig.update_xaxes(dtick="M1", tickformat="%b %Y")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
with b:
    with st.container(border=True):
        st.markdown('<div class="cda-section-title">Claim status</div>', unsafe_allow_html=True)
        stc = claims["status"].value_counts().reset_index()
        stc.columns = ["Status", "Claims"]
        fig = px.pie(stc, names="Status", values="Claims", hole=0.6, color="Status", color_discrete_map=STATUS_COLORS)
        fig.update_layout(height=300)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

a, b = st.columns(2)
with a:
    with st.container(border=True):
        st.markdown('<div class="cda-section-title">Damage category statistics</div>', unsafe_allow_html=True)
        if dets.empty:
            st.caption("No detections in range.")
        else:
            stats = dets.groupby("class_name").agg(
                regions=("class_name", "count"),
                severe=("severity", lambda s: int((s == "SEVERE").sum())),
                model_regions=("source", lambda s: int((s == "model").sum())),
                mean_confidence=("confidence", "mean"),
            ).sort_values("regions", ascending=False).reset_index()
            stats["mean_confidence"] = stats["mean_confidence"].map(lambda v: f"{v * 100:.0f}%" if pd.notna(v) else "n/a (demo)")
            stats.columns = ["Damage type", "Regions", "Severe", "Model detections", "Mean model confidence"]
            st.dataframe(stats, hide_index=True, width="stretch")
with b:
    with st.container(border=True):
        st.markdown('<div class="cda-section-title">Estimated claim cost distribution</div>', unsafe_allow_html=True)
        if damaged.empty:
            st.caption("No estimates in range.")
        else:
            fig = px.box(damaged, x="overall_severity", y="estimated_total", color="overall_severity", points="all",
                         color_discrete_map=SEVERITY_COLORS, category_orders={"overall_severity": ["MINOR", "MODERATE", "SEVERE"]})
            fig.update_layout(height=300, xaxis_title="Preliminary overall severity", yaxis_title="Estimate (₹)", showlegend=False)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

with st.container(border=True):
    st.markdown('<div class="cda-section-title">Export</div>', unsafe_allow_html=True)
    e = st.columns(3)
    export_claims = claims.assign(created_at=claims["created_at"].dt.strftime("%Y-%m-%d %H:%M:%S"))
    e[0].download_button("Claims (CSV)", export_claims.to_csv(index=False).encode("utf-8"), "claims_export.csv", "text/csv", width="stretch")
    if not dets.empty:
        e[1].download_button("Detections (CSV)", dets.assign(created_at=dets["created_at"].astype(str)).to_csv(index=False).encode("utf-8"),
                             "detections_export.csv", "text/csv", width="stretch")
    summary = {
        "generated_for_range": [str(d_from), str(d_to)],
        "inspections": int(len(claims)),
        "includes_sample_data": bool(claims["is_sample"].any()),
        "demo_mode_claims": int((claims["detection_mode"] == "demo").sum()),
        "status_counts": claims["status"].value_counts().to_dict(),
        "severity_counts": dets["severity"].value_counts().to_dict() if not dets.empty else {},
        "estimated_total_sum": float(totals.sum()),
        "note": "Estimates are illustrative and preliminary.",
    }
    e[2].download_button("Summary (JSON)", json.dumps(summary, indent=2).encode("utf-8"), "analytics_summary.json",
                         "application/json", width="stretch")

with st.container(border=True):
    st.markdown('<div class="cda-section-title">Model evaluation</div>', unsafe_allow_html=True)
    info_file = PATHS.models / "training_info.json"
    if info_file.is_file():
        info = json.loads(info_file.read_text(encoding="utf-8"))
        m = info.get("final_metrics", {})
        st.caption(f"Metrics recorded by scripts/train.py on {info.get('trained_at')} (validation split, last epoch).")
        c = st.columns(4)
        for col, k in zip(c, ["precision", "recall", "mAP50", "mAP50-95"]):
            col.metric(k, f"{m[k]:.3f}" if k in m else "n/a")
        st.json(info.get("dataset_summary", {}), expanded=False)
    else:
        st.caption("No trained-model evaluation is available. Metrics appear here only after a real model is trained with "
                   "scripts/train.py --export (and evaluated with scripts/validate.py). No accuracy figures are shown without evaluation.")
