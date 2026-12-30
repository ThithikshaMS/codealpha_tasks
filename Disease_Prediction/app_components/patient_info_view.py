"""Patient Information section — clean white & blue demographics entry."""

import streamlit as st

from app_components.config import SEX_OPTIONS
from app_components.preprocessing_bridge import validate_patient_info
from app_components.state import navigate_to
from app_components.theme import (
    DISEASE_ICON_MAP,
    icon_svg,
    render_badge_html,
    render_compact_disclaimer,
    render_hero_header,
    render_html,
)


def render_patient_info_view() -> None:
    """Render shared patient information inputs in a crisp white & blue card layout."""
    patient_info = st.session_state["patient_info"]
    reset_token = st.session_state["form_reset_counter"]

    age_pill = f"{patient_info['age']} yrs" if patient_info.get("age") is not None else "Pending"
    sex_pill = str(patient_info["sex"]) if patient_info.get("sex") else "Optional"

    render_hero_header(
        title="Patient Information",
        subtitle="Add your basic details once — nothing is pre-filled automatically",
        kpi_pills=[
            {"icon": "user", "value": age_pill, "label": "Age", "tone": "navy"},
            {"icon": "shield", "value": sex_pill[:12], "label": "Biological Sex", "tone": "blue"},
        ],
    )

    render_compact_disclaimer(short=True)

    left, right = st.columns([1.65, 1.0], gap="medium")

    with left:
        with st.container(border=True):
            render_html(
                f"""
                <div class="dp-card-head">
                  <div class="dp-card-title-row">
                    <div class="dp-icon-box">{icon_svg("user", 18)}</div>
                    <div>
                      <div class="dp-card-title">Patient Profile</div>
                      <div class="dp-card-sub">Kept privately in this browser session</div>
                    </div>
                  </div>
                  {render_badge_html("Step 1 of 3", "blue")}
                </div>
                """
            )

            patient_ref = st.text_input(
                "Name or Reference ID (optional)",
                value=patient_info.get("patient_ref") or "",
                placeholder="Optional display label for this session",
                key=f"pi_ref_{reset_token}",
                help="Displayed only inside your session header and results summary.",
            )

            c1, c2 = st.columns(2)
            with c1:
                stored_age = patient_info.get("age")
                age = st.number_input(
                    "Age (years) *",
                    min_value=1,
                    max_value=120,
                    value=int(stored_age) if stored_age is not None else None,
                    step=1,
                    format="%d",
                    placeholder="Enter age (1–120)",
                    key=f"pi_age_{reset_token}",
                    help="Required. Automatically carried into Heart Disease and Diabetes assessments.",
                )

            with c2:
                stored_sex = patient_info.get("sex")
                sex_index = SEX_OPTIONS.index(stored_sex) if stored_sex in SEX_OPTIONS else None
                sex = st.selectbox(
                    "Biological Sex (optional)",
                    options=SEX_OPTIONS,
                    index=sex_index,
                    placeholder="Select biological sex",
                    key=f"pi_sex_{reset_token}",
                    help="Carried into the Heart Disease assessment when Female or Male is selected.",
                )

        st.session_state["patient_info"] = {
            "patient_ref": patient_ref,
            "age": int(age) if age is not None else None,
            "sex": sex,
        }

        validation = validate_patient_info(st.session_state["patient_info"])
        if not validation.is_valid:
            for err in validation.errors:
                st.error(err)
        else:
            st.success("Profile saved — ready for your assessment.")
            for warn in validation.warnings:
                st.caption(f"⚠ {warn}")

    with right:
        with st.container(border=True):
            render_html(
                f"""
                <div class="dp-card-head">
                  <div class="dp-card-title-row">
                    <div class="dp-icon-box blue">{icon_svg("layers", 17)}</div>
                    <div>
                      <div class="dp-card-title">Where Details Are Used</div>
                      <div class="dp-card-sub">Shared automatically where relevant</div>
                    </div>
                  </div>
                </div>
                <div class="dp-status-row">
                  <div class="dp-status-left">
                    <div class="{DISEASE_ICON_MAP['heart_disease'][1]}" style="width:30px;height:30px;">{icon_svg("heart", 15)}</div>
                    <div>
                      <div class="dp-status-name">Heart Disease</div>
                      <div class="dp-status-meta">Uses age &amp; biological sex</div>
                    </div>
                  </div>
                  {render_badge_html("Shared", "blue")}
                </div>
                <div class="dp-status-row">
                  <div class="dp-status-left">
                    <div class="{DISEASE_ICON_MAP['diabetes'][1]}" style="width:30px;height:30px;">{icon_svg("droplet", 15)}</div>
                    <div>
                      <div class="dp-status-name">Diabetes</div>
                      <div class="dp-status-meta">Uses age only</div>
                    </div>
                  </div>
                  {render_badge_html("Age Only", "blue")}
                </div>
                <div class="dp-status-row" style="margin-bottom:0;">
                  <div class="dp-status-left">
                    <div class="{DISEASE_ICON_MAP['breast_cancer'][1]}" style="width:30px;height:30px;">{icon_svg("microscope", 15)}</div>
                    <div>
                      <div class="dp-status-name">Breast Cancer</div>
                      <div class="dp-status-meta">Imaging measurements only</div>
                    </div>
                  </div>
                  {render_badge_html("Separate", "not_started")}
                </div>
                """
            )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    col_prev, _, col_next = st.columns([1.1, 1.4, 1.3])
    with col_prev:
        if st.button("Back to Home", icon=":material/arrow_back:", width="stretch"):
            navigate_to("Home / Introduction")
            st.rerun()
    with col_next:
        if st.button(
            "Open Assessment",
            icon=":material/arrow_forward:",
            type="primary",
            width="stretch",
        ):
            navigate_to("Disease Assessment")
            st.rerun()
