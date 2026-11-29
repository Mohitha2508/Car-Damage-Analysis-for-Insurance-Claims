"""Preliminary repair cost estimation for an inspection."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.assessment.cost_estimator import DISCLAIMER, load_pricing
from src.ui.components import (banner, claim_selector, demo_banner_if_needed, empty_state, kpi, money, no_claims_state,
                               page_header)
from src.ui.state import get_service
from src.ui.theme import CHART_SEQUENCE

page_header("Repair Cost Estimation", "Rule-based preliminary repair, replacement and labour estimate for the selected inspection.", "Inspection")

service = get_service()
claim_id = claim_selector("cost_claim")
if not claim_id:
    no_claims_state()
    st.stop()
claim = service.get_claim(claim_id)
if claim is None:
    st.error("This claim no longer exists.")
    st.stop()

demo_banner_if_needed(claim["detection_mode"])
banner(f"<b>Preliminary estimate.</b> {DISCLAIMER}", "warn", "⚠️")

summary = claim.get("cost_summary") or {}
sym = summary.get("currency_symbol", "₹")
lines = claim.get("cost_lines") or []
if not lines:
    with st.container(border=True):
        empty_state("🧾", "No repair items", "No damaged regions were detected for this inspection, so there is nothing to estimate.")
    st.stop()

df = pd.DataFrame(lines)
parts = float((df["repair_cost"] + df["paint_cost"] + df["replacement_cost"]).sum())
labour = float(df["labour_cost"].sum())
c = st.columns(4)
with c[0]:
    kpi("Parts, repair & paint", money(parts, sym), f"{(df['action'] == 'Replace').sum()} part replacement(s)", "#0B2545")
with c[1]:
    kpi("Labour", money(labour, sym), f"{df['labour_hours'].sum():.1f} hours", "#1D6FD8")
with c[2]:
    kpi(summary.get("tax_label") or "Tax", money(summary.get("tax_amount"), sym), f"rate {summary.get('tax_rate', 0) * 100:.0f}%", "#8DA9C4")
with c[3]:
    kpi("Estimated total", money(summary.get("total"), sym), f"{summary.get('currency', 'INR')} · illustrative", "#E08600")

st.write("")
left, right = st.columns([2.2, 1])
with left:
    with st.container(border=True):
        st.markdown('<div class="cda-section-title">Cost breakdown by damaged region</div>', unsafe_allow_html=True)
        table = pd.DataFrame({
            "Ref": df["damage_ref"],
            "Damaged component": df["component"],
            "Damage type": df["damage_type"],
            "Severity": df["severity"],
            "Action": df["action"],
            "Repair cost": df["repair_cost"],
            "Paint": df["paint_cost"],
            "Replacement cost": df["replacement_cost"],
            "Labour hrs": df["labour_hours"],
            "Labour charge": df["labour_cost"],
            "Estimated total": df["line_total"],
        })
        money_cols = ["Repair cost", "Paint", "Replacement cost", "Labour charge", "Estimated total"]
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(c, format=f"{sym}%.0f") for c in money_cols})
        st.markdown(
            f"<div style='display:flex;justify-content:flex-end;gap:36px;margin-top:6px'>"
            f"<div class='cda-muted'>Subtotal<br/><b>{money(summary.get('subtotal'), sym)}</b></div>"
            f"<div class='cda-muted'>{summary.get('tax_label')}<br/><b>{money(summary.get('tax_amount'), sym)}</b></div>"
            f"<div class='cda-muted'>Estimated total<br/><span class='cda-total'>{money(summary.get('total'), sym)}</span></div></div>",
            unsafe_allow_html=True)
        notes = [(l["damage_ref"], n) for l in lines for n in l.get("notes", [])]
        if notes:
            with st.expander("Estimation notes"):
                for ref, n in notes:
                    st.markdown(f"<div class='cda-reason'>• <b>{ref}</b>: {n}</div>", unsafe_allow_html=True)
        st.download_button("Download breakdown (CSV)", table.to_csv(index=False).encode("utf-8"),
                           file_name=f"{claim_id}_cost_breakdown.csv", mime="text/csv")
with right:
    with st.container(border=True):
        st.markdown('<div class="cda-section-title">Cost composition</div>', unsafe_allow_html=True)
        comp = pd.DataFrame({"Item": ["Repair", "Paint", "Replacement", "Labour"],
                             "Amount": [df["repair_cost"].sum(), df["paint_cost"].sum(), df["replacement_cost"].sum(), labour]})
        comp = comp[comp["Amount"] > 0]
        fig = px.pie(comp, names="Item", values="Amount", hole=0.6, color_discrete_sequence=CHART_SEQUENCE)
        fig.update_layout(height=260, legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center"))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        by_comp = df.groupby("component")["line_total"].sum().sort_values().reset_index()
        fig2 = px.bar(by_comp, x="line_total", y="component", orientation="h", color_discrete_sequence=[CHART_SEQUENCE[1]])
        fig2.update_layout(height=60 + 34 * len(by_comp), xaxis_title=None, yaxis_title=None, title="By component")
        st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})

with st.expander("Rate card in use (configs/pricing.yaml)"):
    try:
        pricing = load_pricing()
        st.caption(f"Version {pricing.get('version')} · labour {money(pricing.get('labour_rate_per_hour'), sym)}/hour · "
                   f"{pricing.get('tax_label')}. Edit configs/pricing.yaml to change rates — no code changes needed. "
                   f"This claim was estimated with rate card version {summary.get('pricing_version')}.")
        rc = pd.DataFrame([{"Component": k, "Repair MINOR": v["repair"]["MINOR"], "Repair MODERATE": v["repair"]["MODERATE"],
                            "Repair SEVERE": v["repair"]["SEVERE"], "Replacement": v.get("replacement"), "Paint": v.get("paint")}
                           for k, v in pricing["components"].items()])
        st.dataframe(rc, hide_index=True, width="stretch")
    except Exception as exc:
        st.error(f"Could not read the pricing configuration: {exc}")
