"""Home page — unified palette, Caduceus emblem, and once-drawing heartbeat SVG."""

from html import escape
from typing import Mapping

import streamlit as st

from app_components.model_loader import LoadedModel
from app_components.preprocessing_bridge import count_completed_features
from app_components.state import navigate_to
from app_components.theme import (
    DISEASE_ICON_MAP,
    caduceus_svg,
    heartbeat_line_svg,
    icon_svg,
    render_badge_html,
    render_compact_disclaimer,
    render_featured_teal_card,
    render_html,
    render_kpi_pills_html,
    render_section_header,
    render_status_badge,
)


def render_home_view(_models: Mapping[str, LoadedModel]) -> None:
    """Render the welcoming, patient-focused Home page."""
    patient_info = st.session_state["patient_info"]
    inputs_map = {
        "heart_disease": st.session_state["heart_inputs"],
        "diabetes": st.session_state["diabetes_inputs"],
        "breast_cancer": st.session_state["breast_cancer_inputs"],
    }

    progress = {
        key: count_completed_features(key, patient_info, inputs_map[key])
        for key in ("heart_disease", "diabetes", "breast_cancer")
    }
    started_forms = sum(1 for done, _ in progress.values() if done > 0)
    age_val = patient_info.get("age")
    sex_val = patient_info.get("sex")
    patient_ref = str(patient_info.get("patient_ref") or "").strip() or "Guest Session"
    has_profile = age_val is not None
    has_results = st.session_state.get("latest_result") is not None

    # 1. Welcome Hero Panel featuring Caduceus emblem + once-drawing heartbeat line
    pills_html = render_kpi_pills_html([
        {"icon": "heart", "value": "3 Areas", "label": "Assessments", "tone": "navy"},
        {"icon": "clipboard", "value": f"{started_forms} / 3", "label": "Started", "tone": "blue"},
        {
            "icon": "user",
            "value": "Done" if has_profile else "Pending",
            "label": "Profile",
            "tone": "teal" if has_profile else "blue",
        },
    ])
    render_html(
        f"""
        <div class="dp-welcome-panel">
          <div class="dp-welcome-left">
            <div class="dp-welcome-emblem">{caduceus_svg(size=54, color="#143A6B", animate=True)}</div>
            <div>
              <h1 class="dp-hero-title">Your Health, One Clearer Picture.</h1>
              <p class="dp-hero-sub">
                Complete a guided assessment across three health areas and explore clear visual summaries in one private session.
              </p>
              {heartbeat_line_svg()}
            </div>
          </div>
          {pills_html}
        </div>
        """
    )

    render_compact_disclaimer(short=True)

    # 2. Main Bento Row: Patient Profile | Clinical Forms | Visual Analytics Spotlight
    col_profile, col_forms, col_visual = st.columns([1.05, 1.1, 1.15], gap="medium")

    with col_profile:
        with st.container(border=True):
            profile_badge = render_badge_html(
                "Done" if has_profile else "Not Started",
                "done" if has_profile else "not_started",
                dot=True,
            )
            age_display = f"{age_val} years" if age_val is not None else "Not added yet"
            sex_display = str(sex_val) if sex_val else "Optional"
            render_html(
                f"""
                <div class="dp-card-head">
                  <div class="dp-card-title-row">
                    <div class="dp-icon-box">{icon_svg("user", 18)}</div>
                    <div>
                      <div class="dp-card-title">Patient Profile</div>
                      <div class="dp-card-sub">Session demographics</div>
                    </div>
                  </div>
                  {profile_badge}
                </div>
                <div style="display:flex;align-items:center;gap:12px;margin:0.85rem 0 0.7rem 0;">
                  <div class="dp-avatar" style="width:44px;height:44px;">{icon_svg("user", 20, "#143A6B")}</div>
                  <div>
                    <div style="font-size:1.06rem;font-weight:800;color:#172B4D;line-height:1.15;">{escape(patient_ref)}</div>
                    <div style="font-size:0.78rem;color:#5B6B85;">Private browser session</div>
                  </div>
                </div>
                <div class="dp-status-row">
                  <span class="dp-status-meta" style="font-size:0.8rem;font-weight:600;">Age</span>
                  <span class="dp-status-name">{escape(age_display)}</span>
                </div>
                <div class="dp-status-row" style="margin-bottom:0.85rem;">
                  <span class="dp-status-meta" style="font-size:0.8rem;font-weight:600;">Biological Sex</span>
                  <span class="dp-status-name">{escape(sex_display)}</span>
                </div>
                """
            )
            if st.button("View / Edit Profile", icon=":material/person:", width="stretch"):
                navigate_to("Patient Information")
                st.rerun()

    with col_forms:
        with st.container(border=True):
            done_forms = sum(1 for done, total in progress.values() if done >= total)
            forms_badge = render_status_badge(done_forms, 3) if started_forms else render_badge_html("3 Forms", "blue")
            form_rows = []
            for key in ("heart_disease", "diabetes", "breast_cancer"):
                ico, box_cls = DISEASE_ICON_MAP[key]
                name = {"heart_disease": "Heart Disease", "diabetes": "Diabetes", "breast_cancer": "Breast Cancer"}[key]
                done, total = progress[key]
                form_rows.append(
                    f'<div class="dp-status-row">'
                    f'<div class="dp-status-left">'
                    f'<div class="{box_cls}" style="width:29px;height:29px;border-radius:9px;">{icon_svg(ico, 14)}</div>'
                    f'<div class="dp-status-name">{name}</div></div>'
                    f'{render_status_badge(done, total)}</div>'
                )

            render_html(
                f"""
                <div class="dp-card-head">
                  <div class="dp-card-title-row">
                    <div class="dp-icon-box blue">{icon_svg("clipboard", 18)}</div>
                    <div>
                      <div class="dp-card-title">Clinical Forms</div>
                      <div class="dp-card-sub">Complete together in one session</div>
                    </div>
                  </div>
                  {forms_badge}
                </div>
                <div style="margin:0.65rem 0 0.85rem 0;">{"".join(form_rows)}</div>
                """
            )
            if st.button("Begin Assessment", icon=":material/assignment:", width="stretch"):
                navigate_to("Disease Assessment")
                st.rerun()

    with col_visual:
        preview_big = "Results Ready" if has_results else "Clear Visuals"
        preview_sub = (
            "Your latest interactive charts and summaries are ready to explore."
            if has_results
            else "Interactive donuts, comparisons, and clear summaries appear here once you submit your assessment."
        )
        render_featured_teal_card(
            kicker="Visual Analytics",
            kicker_icon="chart",
            big_value=preview_big,
            subtitle=preview_sub,
            bars=[24, 38, 30, 52, 44, 62, 48, 70, 58, 66],
            min_height=268,
        )
        st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
        if st.button(
            "View Results" if has_results else "Open Results",
            icon=":material/analytics:",
            width="stretch",
        ):
            navigate_to("Results Dashboard")
            st.rerun()

    # 3. Prominent Open Assessment CTA Strip
    st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        cta_left, cta_right = st.columns([2.4, 1.0], vertical_alignment="center")
        with cta_left:
            render_html(
                f"""
                <div class="dp-card-title-row">
                  <div class="dp-brand-logo-box" style="width:44px;height:44px;">{caduceus_svg(size=30, color="#143A6B")}</div>
                  <div>
                    <div class="dp-card-title" style="font-size:1.05rem;">Ready to begin your assessment?</div>
                    <div class="dp-card-sub" style="font-size:0.82rem;">Enter your clinical details across three simple tabs for a unified visual summary.</div>
                  </div>
                </div>
                """
            )
        with cta_right:
            if st.button(
                "Open Assessment",
                icon=":material/arrow_forward:",
                type="primary",
                width="stretch",
            ):
                navigate_to("Disease Assessment")
                st.rerun()

    # 4. Three Compact Disease-Category Cards
    render_section_header(
        "layers",
        "Health Areas Covered",
        "Three independent clinical assessments in one place",
        tone="blue",
    )

    category_cards = [
        (
            "heart_disease",
            "Heart Disease",
            "Cardiovascular indicators including blood pressure, cholesterol, heart rate, and exercise response.",
        ),
        (
            "diabetes",
            "Diabetes",
            "Metabolic indicators including glucose, blood pressure, BMI, and family history.",
        ),
        (
            "breast_cancer",
            "Breast Cancer",
            "Cell-nucleus measurements from fine-needle aspirate imaging evaluation.",
        ),
    ]

    cols = st.columns(3, gap="medium")
    for col, (key, title, desc) in zip(cols, category_cards):
        ico, box_cls = DISEASE_ICON_MAP[key]
        done, total = progress[key]
        with col:
            render_html(
                f"""
                <div class="dp-card" style="height:100%;">
                  <div class="dp-card-head">
                    <div class="dp-card-title-row">
                      <div class="{box_cls}">{icon_svg(ico, 18)}</div>
                      <div class="dp-card-title">{escape(title)}</div>
                    </div>
                    {render_status_badge(done, total)}
                  </div>
                  <div style="font-size:0.83rem;color:#5B6B85;line-height:1.45;margin-top:0.25rem;">
                    {escape(desc)}
                  </div>
                </div>
                """
            )
