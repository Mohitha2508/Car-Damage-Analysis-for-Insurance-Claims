"""New vehicle inspection: claim form, photo upload, validation and analysis."""
from __future__ import annotations

from datetime import date

import streamlit as st

from config import UPLOADS, VEHICLE_VIEWS
from src.claims.claim_service import ClaimForm, UploadedImage
from src.ui.components import banner, demo_banner_if_needed, page_header
from src.ui.state import get_detector, get_service, set_active_claim
from src.utils.validators import ValidationError, sanitize_filename, validate_image_bytes

page_header("New Vehicle Inspection", "Register the claim, upload vehicle photographs and run the AI damage analysis.", "Inspection")
demo_banner_if_needed()

if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

fk = st.session_state.uploader_key  # bumping this resets every input on the page
form_col, upload_col = st.columns([1, 1.25], gap="large")

with form_col:
    with st.container(border=True):
        st.markdown('<div class="cda-section-title">Claim details</div>', unsafe_allow_html=True)
        claimant = st.text_input("Claimant name", max_chars=100, placeholder="Optional", key=f"claimant_{fk}")
        c = st.columns(2)
        policy = c[0].text_input("Policy number", max_chars=40, placeholder="Optional", key=f"policy_{fk}")
        incident_date = c[1].date_input("Incident date", value=None, max_value=date.today(), format="DD/MM/YYYY", key=f"incident_{fk}")
        description = st.text_area("Incident description", max_chars=1000, height=90, placeholder="Optional — what happened?", key=f"desc_{fk}")

    with st.container(border=True):
        st.markdown('<div class="cda-section-title">Vehicle details</div>', unsafe_allow_html=True)
        registration = st.text_input("Registration number", max_chars=15, placeholder="e.g. TN 09 AB 1234 (optional)", key=f"reg_{fk}")
        c = st.columns(2)
        manufacturer = c[0].text_input("Manufacturer", max_chars=60, placeholder="e.g. Maruti Suzuki", key=f"make_{fk}")
        model = c[1].text_input("Model", max_chars=60, placeholder="e.g. Swift", key=f"model_{fk}")
        c = st.columns(2)
        year = c[0].number_input("Manufacturing year", min_value=0, max_value=2100, value=0, step=1, help="Leave 0 if unknown", key=f"year_{fk}")
        color = c[1].text_input("Colour", max_chars=30, placeholder="Optional", key=f"color_{fk}")

with upload_col:
    with st.container(border=True):
        st.markdown('<div class="cda-section-title">Vehicle photographs</div>', unsafe_allow_html=True)
        st.caption(f"JPG, JPEG or PNG · up to {UPLOADS.max_file_mb:.0f} MB each · max {UPLOADS.max_files_per_claim} photos. "
                   "Photos are processed locally and never sent to external services.")
        files = st.file_uploader("Upload photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True,
                                 key=f"uploader_{st.session_state.uploader_key}", label_visibility="collapsed")
        valid_images: list[UploadedImage] = []
        problems: list[str] = []
        if files:
            if len(files) > UPLOADS.max_files_per_claim:
                problems.append(f"Too many photos: {len(files)} uploaded, the maximum is {UPLOADS.max_files_per_claim}.")
            grid = st.columns(3)
            for i, f in enumerate(files):
                data = f.getvalue()
                result = validate_image_bytes(data, f.name)
                with grid[i % 3]:
                    if result.ok:
                        st.image(data, width="stretch")
                        view = st.selectbox("View", VEHICLE_VIEWS, key=f"view_{st.session_state.uploader_key}_{i}",
                                            help="Which side of the vehicle the photo shows. Used to infer the damaged component.")
                        st.caption(f"{sanitize_filename(f.name)} · {result.width}×{result.height} · {result.size_bytes / 1024:.0f} KB")
                        valid_images.append(UploadedImage(f.name, data, view))
                    else:
                        st.error(f"**{sanitize_filename(f.name)}** — {result.message}")
                        problems.append(f"{sanitize_filename(f.name)}: {result.message}")
        else:
            st.info("Drag and drop photos of the damaged areas. Clear, well-lit photos taken 1–3 m from the vehicle work best.")

    for p in problems:
        st.warning(p)
    ready = bool(valid_images) and not problems
    start = st.button("Start AI analysis", type="primary", disabled=not ready, width="stretch")
    if not ready and files:
        st.caption("Fix the issues above to enable analysis (remove invalid files).")

if start:
    form = ClaimForm(
        claimant_name=claimant, policy_number=policy,
        incident_date=incident_date.isoformat() if incident_date else None,
        incident_description=description, registration_number=registration, manufacturer=manufacturer,
        model=model, manufacture_year=year or None, color=color,
    )
    detector = get_detector()
    with st.status("Running damage analysis…", expanded=True) as status:
        bar = st.progress(0.0)

        def progress(frac: float, msg: str) -> None:
            bar.progress(min(1.0, max(0.0, frac)), text=msg)

        try:
            outcome = get_service().run_inspection(form, valid_images, detector, progress=progress)
        except ValidationError as exc:
            status.update(label="Please correct the form", state="error")
            for line in str(exc).splitlines():
                st.error(line)
            st.stop()
        except Exception as exc:
            status.update(label="Analysis failed", state="error")
            st.error(f"The analysis could not be completed: {exc}. No claim was saved.")
            st.stop()
        status.update(label=f"Analysis complete — claim {outcome.claim_id}", state="complete")

    set_active_claim(outcome.claim_id)
    st.session_state.uploader_key += 1  # clear the uploader for the next inspection
    st.session_state.last_outcome = outcome.__dict__
    st.rerun()

outcome = st.session_state.get("last_outcome")
if outcome:
    with st.container(border=True):
        mode = "simulated demo detections" if outcome["detection_mode"] == "demo" else "AI model detections"
        banner(f"Claim <b>{outcome['claim_id']}</b> created with status <b>Pending Review</b>: {outcome['num_images']} photo(s), "
               f"{outcome['num_damages']} damaged region(s) ({mode}), preliminary severity <b>{outcome['overall_severity']}</b>.",
               "ok", "✅")
        c = st.columns(3)
        if c[0].button("View damage analysis", type="primary", width="stretch"):
            st.session_state.pop("last_outcome", None)
            st.switch_page("app_pages/3_Damage_Analysis.py")
        if c[1].button("View cost estimate", width="stretch"):
            st.session_state.pop("last_outcome", None)
            st.switch_page("app_pages/4_Cost_Estimation.py")
        if c[2].button("Start another inspection", width="stretch"):
            st.session_state.pop("last_outcome", None)
            st.rerun()
