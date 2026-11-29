"""Claim management: search, filter, review status changes, history, reports, deletion."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from config import CLAIM_STATUSES
from src.claims.auth import authenticate
from src.claims.claim_service import TRANSITIONS
from src.ui.components import (banner, demo_banner_if_needed, empty_state, money, page_header, severity_badge,
                               status_badge)
from src.ui.state import REVIEWER, active_claim, current_reviewer, get_service, set_active_claim
from src.utils.validators import ValidationError

page_header("Claim Management", "Search inspections, review AI assessments and record human decisions.", "Claims")
service = get_service()

# ------------------------------------------------------------------ reviewer sign-in
reviewer = current_reviewer()
with st.container(border=True):
    if reviewer:
        c = st.columns([4, 1], vertical_alignment="center")
        c[0].markdown(f"🔐 Signed in as **{reviewer.display_name}** (`{reviewer.username}`, {reviewer.role}). "
                      "You can update review status and delete claims.")
        if c[1].button("Sign out", width="stretch"):
            st.session_state.pop(REVIEWER, None)
            st.rerun()
    else:
        st.markdown('<div class="cda-section-title">Reviewer sign-in</div>', unsafe_allow_html=True)
        if service.repo.count_reviewers() == 0:
            banner("No reviewer accounts exist yet. Create one from a terminal:<br/>"
                   "<code>.venv\\Scripts\\python scripts\\create_reviewer.py --username reviewer1</code>", "info", "👤")
        st.caption("Only authorised human reviewers can change a claim's status. The AI never approves or rejects claims.")
        with st.form("login", clear_on_submit=False):
            c = st.columns([1, 1, 0.6], vertical_alignment="bottom")
            username = c[0].text_input("Username")
            password = c[1].text_input("Password", type="password")
            if c[2].form_submit_button("Sign in", type="primary", width="stretch"):
                attempts = st.session_state.get("login_attempts", 0)
                if attempts >= 5:
                    st.error("Too many failed attempts in this session. Reload the page to try again.")
                else:
                    who = authenticate(username, password)
                    if who:
                        st.session_state[REVIEWER] = who
                        st.session_state["login_attempts"] = 0
                        st.rerun()
                    st.session_state["login_attempts"] = attempts + 1
                    st.error("Invalid username or password.")

# ------------------------------------------------------------------ search & filters
with st.container(border=True):
    st.markdown('<div class="cda-section-title">Search claims</div>', unsafe_allow_html=True)
    f = st.columns([1.6, 1.6, 1.4, 0.9])
    search = f[0].text_input("Claim ID, registration or claimant", placeholder="e.g. CLM-2026… or TN 09")
    statuses = f[1].multiselect("Status", CLAIM_STATUSES, placeholder="All statuses")
    dates = f[2].date_input("Inspection date range", value=(date.today() - timedelta(days=365), date.today()), format="DD/MM/YYYY")
    include_sample = f[3].toggle("Sample data", value=True)
    d_from, d_to = (dates if isinstance(dates, tuple) and len(dates) == 2 else (None, None))
    rows = service.list_claims(search=search or None, statuses=statuses or None,
                               date_from=d_from.isoformat() if d_from else None, date_to=d_to.isoformat() if d_to else None,
                               include_sample=include_sample)
    if not rows:
        empty_state("🔎", "No matching claims", "Adjust the search text, status or date range.")
        st.stop()
    df = pd.DataFrame(rows)
    view = pd.DataFrame({
        "Claim ID": df["claim_id"],
        "Date": pd.to_datetime(df["created_at"]).dt.strftime("%d %b %Y %H:%M"),
        "Registration": df["registration_number"].fillna("—"),
        "Vehicle": (df["manufacturer"].fillna("") + " " + df["model"].fillna("")).str.strip().replace("", "—"),
        "Damages": df["num_damages"],
        "Severity": df["overall_severity"],
        "Status": df["status"],
        "Estimate": df["estimated_total"],
        "Mode": df["detection_mode"].map({"demo": "Demo", "model": "Model"}),
        "Sample": df["is_sample"].astype(bool),
    })
    event = st.dataframe(view, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                         column_config={"Estimate": st.column_config.NumberColumn(format="₹%.0f")}, key="claims_table")
    st.caption(f"{len(view)} claim(s). Select a row to open its details.")
    selected_rows = event.selection.rows if event and event.selection else []
    if selected_rows:
        set_active_claim(view.iloc[selected_rows[0]]["Claim ID"])

claim_id = active_claim() if active_claim() in set(df["claim_id"]) else df["claim_id"].iloc[0]
claim = service.get_claim(claim_id)
if claim is None:
    st.stop()

# ------------------------------------------------------------------ claim details
st.markdown(f"### {claim_id} &nbsp; {status_badge(claim['status'])} {severity_badge(claim.get('overall_severity'))}"
            + (" <span class='cda-badge' style='background:#EEF2F7;color:#5B6573'>SAMPLE</span>" if claim.get("is_sample") else ""),
            unsafe_allow_html=True)
demo_banner_if_needed(claim["detection_mode"])

tab_overview, tab_review, tab_history, tab_report = st.tabs(["Overview", "Review decision", "Assessment history", "Report"])

with tab_overview:
    v = claim["vehicle"]
    c = st.columns(3)
    with c[0]:
        with st.container(border=True):
            st.markdown('<div class="cda-section-title">Claim</div>', unsafe_allow_html=True)
            st.markdown(f"**Inspected:** {claim['created_at'].replace('T', ' ')}  \n**Claimant:** {claim.get('claimant_name') or '—'}  \n"
                        f"**Policy:** {claim.get('policy_number') or '—'}  \n**Incident date:** {claim.get('incident_date') or '—'}")
    with c[1]:
        with st.container(border=True):
            st.markdown('<div class="cda-section-title">Vehicle</div>', unsafe_allow_html=True)
            st.markdown(f"**Registration:** {v.get('registration_number') or '—'}  \n**Make / model:** "
                        f"{(v.get('manufacturer') or '') + ' ' + (v.get('model') or '')}  \n"
                        f"**Year:** {v.get('manufacture_year') or '—'}  \n**Colour:** {v.get('color') or '—'}")
    with c[2]:
        with st.container(border=True):
            s = claim.get("cost_summary") or {}
            st.markdown('<div class="cda-section-title">Assessment</div>', unsafe_allow_html=True)
            st.markdown(f"**Photos:** {len(claim['inspections'])}  \n**Damaged regions:** {sum(len(i['damages']) for i in claim['inspections'])}  \n"
                        f"**Estimate:** {money(s.get('total'), s.get('currency_symbol'))}  \n**Detection:** "
                        f"{'Simulated (demo)' if claim['detection_mode'] == 'demo' else 'AI model'}")
    with st.container(border=True):
        st.markdown('<div class="cda-section-title">AI assessment summary</div>', unsafe_allow_html=True)
        st.write(claim.get("ai_summary"))
        if claim.get("incident_description"):
            st.markdown(f"**Incident description:** {claim['incident_description']}")
    thumbs = st.columns(min(4, max(1, len(claim["inspections"]))))
    for i, insp in enumerate(claim["inspections"]):
        try:
            thumbs[i % len(thumbs)].image(str(service.annotated_path(insp["annotated_path"])),
                                          caption=f"Photo {insp['image_index']}", width="stretch")
        except Exception:
            thumbs[i % len(thumbs)].warning("Image unavailable")
    c = st.columns([1, 1, 3])
    if c[0].button("Open damage analysis", width="stretch"):
        st.switch_page("app_pages/3_Damage_Analysis.py")
    if c[1].button("Open cost estimate", width="stretch"):
        st.switch_page("app_pages/4_Cost_Estimation.py")

with tab_review:
    if not reviewer:
        banner("Sign in as an authorised reviewer (top of this page) to change the review status.", "info", "🔐")
    else:
        allowed = sorted(TRANSITIONS[claim["status"]], key=CLAIM_STATUSES.index)
        with st.form(f"review_{claim_id}", clear_on_submit=True):
            st.markdown(f"Current status: {status_badge(claim['status'])}", unsafe_allow_html=True)
            new_status = st.selectbox("New status", allowed)
            notes = st.text_area("Reviewer notes", max_chars=1000, placeholder="Required for Approved / Rejected decisions")
            confirm = st.checkbox("I have reviewed the photographs and the AI assessment, and this decision is my own.")
            if st.form_submit_button("Record decision", type="primary"):
                if not confirm:
                    st.error("Please confirm that this is your own human review decision.")
                else:
                    try:
                        service.update_status(claim_id, new_status, reviewer, notes)
                        st.success(f"Status changed to {new_status}.")
                        st.rerun()
                    except (ValidationError, PermissionError) as exc:
                        st.error(str(exc))

        with st.expander("Danger zone — delete claim"):
            st.caption("Permanently deletes the claim, its images, detections, cost estimate, review history and reports. "
                       "This cannot be undone.")

            @st.dialog("Delete claim permanently?")
            def confirm_delete():
                st.warning(f"This permanently deletes **{claim_id}** and all associated files.")
                typed = st.text_input("Type the claim ID to confirm")
                if st.button("Delete permanently", type="primary", disabled=typed != claim_id):
                    try:
                        service.delete_claim(claim_id, typed, reviewer)
                        set_active_claim(None)
                        st.rerun()
                    except (ValueError, PermissionError) as exc:
                        st.error(str(exc))

            if st.button("Delete this claim…"):
                confirm_delete()

with tab_history:
    hist = pd.DataFrame(claim["review_history"])
    if hist.empty:
        st.caption("No history recorded.")
    else:
        hist = hist.rename(columns={"changed_at": "Time", "old_status": "From", "new_status": "To", "reviewer": "By", "notes": "Notes"})
        hist["Time"] = hist["Time"].str.replace("T", " ")
        st.dataframe(hist[["Time", "From", "To", "By", "Notes"]], hide_index=True, width="stretch")
    with st.container(border=True):
        st.markdown('<div class="cda-section-title">Severity reasoning (claim level)</div>', unsafe_allow_html=True)
        for r in claim.get("severity_reasons") or []:
            st.markdown(f"<div class='cda-reason'>• {r}</div>", unsafe_allow_html=True)

with tab_report:
    st.caption("A PDF report with vehicle details, original and annotated photos, detections, severity, the cost breakdown, "
               "review status and disclaimers.")
    key = f"pdf_{claim_id}"
    if st.button("Generate PDF report", type="primary"):
        with st.spinner("Building PDF…"):
            try:
                path = service.generate_report(claim_id)
                st.session_state[key] = (path.name, path.read_bytes())
            except Exception as exc:
                st.error(f"Report generation failed: {exc}")
    if key in st.session_state:
        name, data = st.session_state[key]
        st.download_button("Download PDF report", data, file_name=name, mime="application/pdf", type="primary")
        st.caption(f"{name} · {len(data) / 1024:.0f} KB")
