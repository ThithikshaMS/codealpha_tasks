"""HealthPulse ML — Streamlit application entry point.

Run with:
    .\\venv\\Scripts\\streamlit.exe run app.py
"""

import streamlit as st

from app_components.assessment_view import render_assessment_view
from app_components.config import DISEASE_METADATA
from app_components.home_view import render_home_view
from app_components.model_loader import load_models_cached
from app_components.patient_info_view import render_patient_info_view
from app_components.preprocessing_bridge import count_completed_features
from app_components.results_view import render_results_view
from app_components.state import NAV_PAGES, init_session_state, navigate_to
from app_components.theme import (
    CADUCEUS_PNG_PATH,
    DISEASE_ACCENT_HEX,
    NAV_MATERIAL_ICONS,
    NAV_SHORT_LABELS,
    caduceus_svg,
    icon_svg,
    inject_theme,
    render_html,
    render_top_bar,
)


def _render_sidebar_drawer(drawer_open: bool) -> None:
    """Render the hidden hover-reveal white & navy-blue navigation drawer."""
    with st.sidebar:
        top_left, top_right = st.columns([3.2, 1.0], vertical_alignment="center")
        with top_left:
            render_html(
                f"""
                <div class="dp-brand" style="margin-bottom:0.35rem;">
                  <div class="dp-brand-logo-box">{caduceus_svg(size=28, color="#143A6B")}</div>
                  <div>
                    <div class="dp-brand-name">HealthPulse ML</div>
                    <div class="dp-brand-sub">Health Assessment</div>
                  </div>
                </div>
                """
            )
        with top_right:
            if drawer_open:
                if st.button(
                    "",
                    key="drawer_close_btn",
                    icon=":material/close:",
                    help="Close menu",
                ):
                    st.session_state["drawer_open"] = False
                    st.rerun()

        st.markdown(
            '<div style="font-size:0.68rem;font-weight:700;color:#5B6B85;'
            'letter-spacing:0.06em;text-transform:uppercase;margin:0.9rem 0 0.45rem 4px;">Navigation</div>',
            unsafe_allow_html=True,
        )
        active = st.session_state["active_page"]
        for page_name in NAV_PAGES:
            is_active = page_name == active
            if st.button(
                NAV_SHORT_LABELS[page_name],
                key=f"sidenav_{page_name}",
                icon=NAV_MATERIAL_ICONS[page_name],
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                navigate_to(page_name)
                st.rerun()

        st.markdown(
            '<div style="font-size:0.68rem;font-weight:700;color:#5B6B85;'
            'letter-spacing:0.06em;text-transform:uppercase;margin:1.3rem 0 0.45rem 4px;">Your Progress</div>',
            unsafe_allow_html=True,
        )
        patient_info = st.session_state["patient_info"]
        inputs_map = {
            "heart_disease": st.session_state["heart_inputs"],
            "diabetes": st.session_state["diabetes_inputs"],
            "breast_cancer": st.session_state["breast_cancer_inputs"],
        }
        for key in ("heart_disease", "diabetes", "breast_cancer"):
            done, total = count_completed_features(key, patient_info, inputs_map[key])
            pct = int(round((done / total) * 100)) if total else 0
            bar_color = "#13A38B" if pct == 100 else DISEASE_ACCENT_HEX.get(key, "#2F7FD1")
            render_html(
                f"""
                <div style="margin-bottom:0.6rem;padding:0 2px;">
                  <div style="display:flex;justify-content:space-between;font-size:0.74rem;font-weight:600;color:#172B4D;margin-bottom:4px;">
                    <span>{DISEASE_METADATA[key]['display_name']}</span>
                    <span style="color:#5B6B85;">{pct}%</span>
                  </div>
                  <div class="dp-prog-track">
                    <div class="dp-prog-fill" style="width:{pct}%;background:{bar_color};"></div>
                  </div>
                </div>
                """
            )

        render_html(
            f"""
            <div style="margin-top:1.3rem;padding:0.72rem 0.85rem;background:#F6F9FD;
                 border:1px solid #DCE6F2;border-radius:12px;font-size:0.72rem;
                 color:#5B6B85;line-height:1.4;">
              <div style="display:flex;align-items:center;gap:6px;font-weight:700;color:#143A6B;margin-bottom:2px;">
                {icon_svg("shield", 13, "#143A6B")} Research Demo Only
              </div>
              Educational prototype. Results are not a medical diagnosis.
            </div>
            """
        )


def main() -> None:
    page_icon = str(CADUCEUS_PNG_PATH) if CADUCEUS_PNG_PATH.exists() else "🩺"
    st.set_page_config(
        page_title="HealthPulse ML — Health Assessment",
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()
    drawer_open = bool(st.session_state.get("drawer_open", False))
    inject_theme(drawer_open=drawer_open)

    models, load_error = load_models_cached()
    _render_sidebar_drawer(drawer_open=drawer_open)

    if load_error or models is None:
        st.error(
            "Unable to start the application right now because one or more required "
            f"components could not be loaded:\n\n`{load_error}`"
        )
        st.stop()

    render_top_bar(st.session_state["patient_info"])
    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)

    page = st.session_state["active_page"]
    if page == "Home / Introduction":
        render_home_view(models)
    elif page == "Patient Information":
        render_patient_info_view()
    elif page == "Disease Assessment":
        render_assessment_view(models)
    elif page == "Results Dashboard":
        render_results_view()


if __name__ == "__main__":
    main()
