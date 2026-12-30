"""Disease Assessment section — crisp white & blue clinical data-entry interface."""

from typing import Any, Dict, Mapping

import streamlit as st

from app_components.charts import build_completion_progress_chart
from app_components.config import (
    BREAST_CANCER_FEATURE_SPECS,
    DIABETES_FEATURE_SPECS,
    DIABETES_INVALID_ZERO_COLUMNS,
    DISEASE_METADATA,
    FeatureSpec,
    HEART_FEATURE_SPECS,
    SEX_LABEL_TO_CODE,
)
from app_components.inference import run_unified_assessment
from app_components.model_loader import LoadedModel
from app_components.preprocessing_bridge import count_completed_features
from app_components.state import clear_all_inputs, navigate_to
from app_components.theme import (
    DISEASE_ACCENT_HEX,
    DISEASE_ICON_MAP,
    icon_svg,
    progress_ring_svg,
    render_badge_html,
    render_compact_disclaimer,
    render_hero_header,
    render_html,
    render_status_badge,
)


def _render_feature_widget(
    disease_key: str,
    spec: FeatureSpec,
    current_value: Any,
    reset_token: int,
) -> Any:
    """Render one un-defaulted input widget matching ``spec``."""
    widget_key = f"{disease_key}_{spec.name}_{reset_token}"
    label = f"{spec.label} ({spec.unit})" if spec.unit else spec.label

    if spec.kind == "categorical":
        codes = [code for code, _ in spec.options]
        labels = [text for _, text in spec.options]
        selected_index = (
            codes.index(float(current_value))
            if (current_value is not None and float(current_value) in codes)
            else None
        )
        chosen_label = st.selectbox(
            label,
            options=labels,
            index=selected_index,
            placeholder="Select option",
            help=spec.help_text,
            key=widget_key,
        )
        if chosen_label is None:
            return None
        return codes[labels.index(chosen_label)]

    if spec.kind == "int":
        return st.number_input(
            label,
            min_value=int(spec.min_value) if spec.min_value is not None else None,
            max_value=int(spec.max_value) if spec.max_value is not None else None,
            value=int(current_value) if current_value is not None else None,
            step=int(spec.step),
            format=spec.fmt,
            placeholder=spec.placeholder,
            help=spec.help_text,
            key=widget_key,
        )

    return st.number_input(
        label,
        min_value=float(spec.min_value) if spec.min_value is not None else None,
        max_value=float(spec.max_value) if spec.max_value is not None else None,
        value=float(current_value) if current_value is not None else None,
        step=float(spec.step),
        format=spec.fmt,
        placeholder=spec.placeholder,
        help=spec.help_text,
        key=widget_key,
    )


def _render_heart_tab(patient_info: Mapping[str, Any], reset_token: int) -> None:
    heart_inputs: Dict[str, Any] = st.session_state["heart_inputs"]
    shared_age = patient_info.get("age")
    shared_sex = patient_info.get("sex")

    with st.container(border=True):
        done, total = count_completed_features("heart_disease", patient_info, heart_inputs)
        render_html(
            f"""
            <div class="dp-card-head">
              <div class="dp-card-title-row">
                <div class="{DISEASE_ICON_MAP['heart_disease'][1]}">{icon_svg("heart", 18)}</div>
                <div>
                  <div class="dp-card-title">Heart Disease Assessment</div>
                  <div class="dp-card-sub">Cardiovascular &amp; exercise measurements</div>
                </div>
              </div>
              {render_status_badge(done, total)}
            </div>
            """
        )

        age_chip = (
            render_badge_html(f"Age: {shared_age} yrs", "done")
            if shared_age is not None
            else render_badge_html("Age: Add in Patient Info", "not_started")
        )
        sex_chip = (
            render_badge_html(f"Sex: {shared_sex}", "done")
            if shared_sex in SEX_LABEL_TO_CODE
            else render_badge_html("Sex: Select below", "blue")
        )
        st.markdown(
            f'<div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:0.75rem;">{age_chip}{sex_chip}</div>',
            unsafe_allow_html=True,
        )

        vitals_names = {"trestbps", "chol", "thalach", "oldpeak"}
        vitals_specs = [s for s in HEART_FEATURE_SPECS if s.name in vitals_names]
        cat_specs = [
            s for s in HEART_FEATURE_SPECS
            if s.name != "age" and s.name not in vitals_names
            and not (s.name == "sex" and shared_sex in SEX_LABEL_TO_CODE)
        ]

        st.caption("Vitals & Exercise Measurements")
        vc = st.columns(2)
        for idx, spec in enumerate(vitals_specs):
            with vc[idx % 2]:
                heart_inputs[spec.name] = _render_feature_widget("heart_disease", spec, heart_inputs.get(spec.name), reset_token)

        st.markdown("<div style='height:0.3rem;'></div>", unsafe_allow_html=True)
        st.caption("Clinical & ECG Findings")
        cc = st.columns(2)
        for idx, spec in enumerate(cat_specs):
            with cc[idx % 2]:
                heart_inputs[spec.name] = _render_feature_widget("heart_disease", spec, heart_inputs.get(spec.name), reset_token)

        if shared_sex in SEX_LABEL_TO_CODE:
            heart_inputs["sex"] = SEX_LABEL_TO_CODE[shared_sex]

        st.session_state["heart_inputs"] = heart_inputs

        st.session_state["allow_imputation"]["heart_disease"] = st.checkbox(
            "Allow blank fields to be filled automatically (optional)",
            value=st.session_state["allow_imputation"]["heart_disease"],
            key=f"impute_heart_{reset_token}",
            help="Unchecked by default. If enabled, missing values are estimated and noted on your Results page.",
        )


def _render_diabetes_tab(patient_info: Mapping[str, Any], reset_token: int) -> None:
    diabetes_inputs: Dict[str, Any] = st.session_state["diabetes_inputs"]
    shared_age = patient_info.get("age")

    with st.container(border=True):
        done, total = count_completed_features("diabetes", patient_info, diabetes_inputs)
        render_html(
            f"""
            <div class="dp-card-head">
              <div class="dp-card-title-row">
                <div class="{DISEASE_ICON_MAP['diabetes'][1]}">{icon_svg("droplet", 18)}</div>
                <div>
                  <div class="dp-card-title">Diabetes Assessment</div>
                  <div class="dp-card-sub">Metabolic &amp; glucose measurements</div>
                </div>
              </div>
              {render_status_badge(done, total)}
            </div>
            """
        )

        age_chip = (
            render_badge_html(f"Age: {shared_age} yrs", "done")
            if shared_age is not None
            else render_badge_html("Age: Add in Patient Info", "not_started")
        )
        zero_note = render_badge_html("0 treated as missing for lab values", "blue")
        st.markdown(
            f'<div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:0.75rem;">{age_chip}{zero_note}</div>',
            unsafe_allow_html=True,
        )

        form_specs = [spec for spec in DIABETES_FEATURE_SPECS if spec.name != "Age"]
        cols = st.columns(2)
        for idx, spec in enumerate(form_specs):
            with cols[idx % 2]:
                diabetes_inputs[spec.name] = _render_feature_widget("diabetes", spec, diabetes_inputs.get(spec.name), reset_token)

        st.session_state["diabetes_inputs"] = diabetes_inputs
        st.caption(
            "Entering 0 for "
            + ", ".join(DIABETES_INVALID_ZERO_COLUMNS)
            + " is treated as a missing measurement. Pregnancies = 0 is valid."
        )

        st.session_state["allow_imputation"]["diabetes"] = st.checkbox(
            "Allow blank fields to be filled automatically (optional)",
            value=st.session_state["allow_imputation"]["diabetes"],
            key=f"impute_diabetes_{reset_token}",
            help="Unchecked by default. If enabled, missing values are estimated and noted on your Results page.",
        )


def _render_breast_cancer_tab(reset_token: int) -> None:
    bc_inputs: Dict[str, Any] = st.session_state["breast_cancer_inputs"]

    with st.container(border=True):
        done = sum(1 for s in BREAST_CANCER_FEATURE_SPECS if bc_inputs.get(s.name) is not None)
        total = len(BREAST_CANCER_FEATURE_SPECS)
        render_html(
            f"""
            <div class="dp-card-head">
              <div class="dp-card-title-row">
                <div class="{DISEASE_ICON_MAP['breast_cancer'][1]}">{icon_svg("microscope", 18)}</div>
                <div>
                  <div class="dp-card-title">Breast Cancer Assessment</div>
                  <div class="dp-card-sub">Fine-needle aspirate imaging measurements</div>
                </div>
              </div>
              {render_status_badge(done, total)}
            </div>
            """
        )

        for group_name, expanded in [("Mean", True), ("Standard Error", False), ("Worst", False)]:
            group_specs = [spec for spec in BREAST_CANCER_FEATURE_SPECS if spec.group == group_name]
            filled = sum(1 for spec in group_specs if bc_inputs.get(spec.name) is not None)
            with st.expander(f"{group_name} Measurements  ({filled} / {len(group_specs)})", expanded=expanded):
                cols = st.columns(2)
                for idx, spec in enumerate(group_specs):
                    with cols[idx % 2]:
                        bc_inputs[spec.name] = _render_feature_widget("breast_cancer", spec, bc_inputs.get(spec.name), reset_token)

        st.session_state["breast_cancer_inputs"] = bc_inputs

        st.session_state["allow_imputation"]["breast_cancer"] = st.checkbox(
            "Allow blank fields to be filled automatically (optional)",
            value=st.session_state["allow_imputation"]["breast_cancer"],
            key=f"impute_bc_{reset_token}",
            help="Unchecked by default. If enabled, missing values are estimated and noted on your Results page.",
        )


def render_assessment_view(models: Mapping[str, LoadedModel]) -> None:
    """Render all three clinical forms, live completion chart, and unified submit."""
    patient_info = st.session_state["patient_info"]
    reset_token = st.session_state["form_reset_counter"]

    inputs_map_init = {
        "heart_disease": st.session_state["heart_inputs"],
        "diabetes": st.session_state["diabetes_inputs"],
        "breast_cancer": st.session_state["breast_cancer_inputs"],
    }
    total_done = sum(
        count_completed_features(k, patient_info, inputs_map_init[k])[0]
        for k in ("heart_disease", "diabetes", "breast_cancer")
    )
    total_all = sum(
        count_completed_features(k, patient_info, inputs_map_init[k])[1]
        for k in ("heart_disease", "diabetes", "breast_cancer")
    )
    overall_pct = int(round((total_done / total_all) * 100)) if total_all else 0

    render_hero_header(
        title="Health Assessment",
        subtitle="Complete the three sections below and submit together for your visual summary",
        kpi_pills=[
            {"icon": "clipboard", "value": f"{overall_pct}%", "label": "Progress", "tone": "teal" if overall_pct == 100 else "blue"},
            {"icon": "layers", "value": "3 Forms", "label": "One Submit", "tone": "navy"},
        ],
    )

    render_compact_disclaimer(short=True)

    tab_heart, tab_diabetes, tab_bc = st.tabs([
        ":material/favorite: Heart Disease",
        ":material/water_drop: Diabetes",
        ":material/biotech: Breast Cancer",
    ])

    with tab_heart:
        _render_heart_tab(patient_info, reset_token)
    with tab_diabetes:
        _render_diabetes_tab(patient_info, reset_token)
    with tab_bc:
        _render_breast_cancer_tab(reset_token)

    inputs_map = {
        "heart_disease": st.session_state["heart_inputs"],
        "diabetes": st.session_state["diabetes_inputs"],
        "breast_cancer": st.session_state["breast_cancer_inputs"],
    }
    completion_items = []
    for key in ("heart_disease", "diabetes", "breast_cancer"):
        done, total = count_completed_features(key, patient_info, inputs_map[key])
        completion_items.append((DISEASE_METADATA[key]["display_name"], done, total))

    st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)
    comp_left, comp_right = st.columns([1.85, 1.0], gap="medium", vertical_alignment="center")

    with comp_left:
        with st.container(border=True):
            done_sum = sum(d for _, d, _ in completion_items)
            total_sum = sum(t for _, _, t in completion_items)
            render_html(
                f"""
                <div class="dp-card-head" style="margin-bottom:0.25rem;flex-wrap:wrap;gap:14px;">
                  <div class="dp-card-title-row">
                    {progress_ring_svg(done_sum, total_sum, size=72, accent="#2F7FD1", label="Assessment Progress")}
                  </div>
                  {render_status_badge(done_sum, total_sum)}
                </div>
                """
            )
            st.altair_chart(
                build_completion_progress_chart(completion_items),
                width="stretch",
                theme="streamlit",
            )

    with comp_right:
        with st.container(border=True):
            submit_clicked = st.button(
                "Submit Assessment",
                icon=":material/play_arrow:",
                type="primary",
                width="stretch",
            )
            st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Patient Info", icon=":material/arrow_back:", width="stretch"):
                    navigate_to("Patient Information")
                    st.rerun()
            with b2:
                if st.button("Clear All", icon=":material/restart_alt:", width="stretch"):
                    clear_all_inputs()
                    st.rerun()

    if submit_clicked:
        assessment_result = run_unified_assessment(
            models=models,
            patient_info=patient_info,
            inputs_by_disease=inputs_map,
            allow_imputation_by_disease=st.session_state["allow_imputation"],
        )
        st.session_state["latest_result"] = assessment_result

        any_failed = any(not r.success for r in assessment_result.disease_results.values())
        any_succeeded = any(r.success for r in assessment_result.disease_results.values())
        if any_failed:
            st.warning(
                "Please review the missing or invalid entries below before continuing."
            )
            for key in ("heart_disease", "diabetes", "breast_cancer"):
                res = assessment_result.disease_results[key]
                if not res.success:
                    with st.expander(f"{res.display_name} — {len(res.errors)} item(s) to check", expanded=True):
                        for err in res.errors:
                            st.error(err)
            if any_succeeded:
                if st.button(
                    "View Completed Results",
                    icon=":material/analytics:",
                    type="primary",
                ):
                    navigate_to("Results Dashboard")
                    st.rerun()
        else:
            navigate_to("Results Dashboard")
            st.rerun()
