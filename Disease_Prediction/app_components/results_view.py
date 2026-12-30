"""Results Dashboard — white & blue visual analytics with collapsible Technical Details."""

from html import escape
from typing import List

import pandas as pd
import streamlit as st

from app_components.charts import (
    build_combined_comparison_chart,
    build_disease_donut_chart,
    build_disease_threshold_bullet_chart,
    build_home_model_performance_chart,
    build_positive_negative_stacked_chart,
    build_threshold_margin_chart,
)
from app_components.inference import UnifiedAssessmentResult
from app_components.state import clear_all_inputs, navigate_to
from app_components.theme import (
    DISEASE_ICON_MAP,
    caduceus_svg,
    icon_svg,
    render_badge_html,
    render_compact_disclaimer,
    render_featured_teal_card,
    render_hero_header,
    render_html,
    render_section_header,
    sample_chart_preview_svg,
)


def _format_extreme_names(keys: List[str], result: UnifiedAssessmentResult) -> str:
    return ", ".join(result.disease_results[k].display_name for k in keys)


def _disease_icon_cls(key: str) -> tuple[str, str]:
    return DISEASE_ICON_MAP.get(key, ("pulse", "dp-icon-box"))


def _patient_friendly_summary(item) -> str:
    """Concise plain-language summary without developer/ML jargon."""
    pos_pct = item.positive_probability * 100.0
    thr_pct = item.threshold * 100.0
    cmp_text = "at or above" if item.predicted_class == 1 else "below"
    if item.disease_key == "breast_cancer":
        cls_text = "Malignant" if item.predicted_class == 1 else "Benign"
        return f"{pos_pct:.1f}% positive ({cls_text}), {cmp_text} the {thr_pct:.0f}% threshold. Not a medical diagnosis."
    cls_text = "positive" if item.predicted_class == 1 else "negative"
    return f"{pos_pct:.1f}% positive ({cls_text}), {cmp_text} the {thr_pct:.0f}% threshold. Not a medical diagnosis."


def render_results_view() -> None:
    """Render the white & blue graph-based Results Dashboard."""
    result: UnifiedAssessmentResult | None = st.session_state.get("latest_result")

    if result is None:
        render_hero_header(
            title="Your Results",
            subtitle="Submit your assessment to explore interactive visual summaries",
            kpi_pills=[
                {"icon": "layers", "value": "Awaiting", "label": "Assessment", "tone": "sky"},
            ],
        )
        render_compact_disclaimer(short=True)

        with st.container(border=True):
            render_html(
                f"""
                <div style="text-align:center;padding:1.25rem 1rem 0.65rem 1rem;">
                  <div class="dp-welcome-emblem" style="width:62px;height:62px;margin:0 auto 0.85rem auto;">
                    {caduceus_svg(size=42, color="#143A6B", animate=True)}
                  </div>
                  <div style="font-size:1.18rem;font-weight:800;color:#143A6B;">No Results Yet</div>
                  <div style="font-size:0.88rem;color:#5B6B85;margin:0.3rem auto 0.85rem auto;max-width:440px;">
                    Complete your patient details and health assessment to generate your interactive summary charts.
                  </div>
                </div>
                {sample_chart_preview_svg()}
                <div style="height:0.85rem;"></div>
                """
            )
            _, b1, b2, _ = st.columns([0.9, 1.1, 1.1, 0.9])
            with b1:
                if st.button("Patient Info", icon=":material/person:", width="stretch"):
                    navigate_to("Patient Information")
                    st.rerun()
            with b2:
                if st.button("Open Assessment", icon=":material/assignment:", type="primary", width="stretch"):
                    navigate_to("Disease Assessment")
                    st.rerun()
        return

    patient = result.patient_summary
    ref_text = patient.get("patient_ref") or "Guest Session"
    age_text = f"{patient.get('age')} yrs" if patient.get("age") is not None else "—"
    sex_text = str(patient.get("sex") or "—")
    completed_count = sum(1 for r in result.disease_results.values() if r.success)

    render_hero_header(
        title="Your Results Summary",
        subtitle=f"{ref_text}  ·  {age_text}  ·  {sex_text}  ·  {result.submitted_at}",
        kpi_pills=[
            {"icon": "check", "value": f"{completed_count} / 3", "label": "Completed", "tone": "teal" if completed_count == 3 else "blue"},
        ],
    )

    render_compact_disclaimer(short=False)

    # -----------------------------------------------------------------------
    # 1. Top Bento Row — Highest / Lowest / Summary Status
    # -----------------------------------------------------------------------
    extremes = result.extremes
    s1, s2, s3 = st.columns([1.25, 1.15, 1.1], gap="medium")

    with s1:
        if extremes.highest_value is not None:
            high_names = _format_extreme_names(extremes.highest_keys, result)
            tie_lbl = " (Tie)" if len(extremes.highest_keys) > 1 else ""
            bars_vals = [
                int(max(18, min(100, (result.disease_results[k].positive_probability or 0.0) * 100)))
                for k in ("heart_disease", "diabetes", "breast_cancer")
            ]
            expanded_bars = [
                bars_vals[0], max(20, bars_vals[0] - 12),
                bars_vals[1], max(20, bars_vals[1] + 8),
                bars_vals[2], max(20, bars_vals[2] - 10),
                int(extremes.highest_value * 100),
            ]
            render_featured_teal_card(
                kicker=f"Highest Estimate{tie_lbl}",
                kicker_icon="trending_up",
                big_value=f"{extremes.highest_value * 100:.1f}%",
                subtitle=f"{high_names} · Highest numerical estimate only — not greatest actual medical risk.",
                bars=expanded_bars,
            )
        else:
            render_featured_teal_card(
                kicker="Highest Estimate",
                kicker_icon="trending_up",
                big_value="—",
                subtitle="No assessments completed yet.",
            )

    with s2:
        if extremes.lowest_value is not None:
            low_names = _format_extreme_names(extremes.lowest_keys, result)
            tie_lbl = " (Tie)" if len(extremes.lowest_keys) > 1 else ""
            render_html(
                f"""
                <div class="dp-card" style="min-height:215px;display:flex;flex-direction:column;justify-content:space-between;">
                  <div class="dp-card-head">
                    <div class="dp-card-title-row">
                      <div class="dp-icon-box blue">{icon_svg("trending_down", 18)}</div>
                      <div>
                        <div class="dp-card-title">Lowest Estimate{tie_lbl}</div>
                        <div class="dp-card-sub">{escape(low_names)}</div>
                      </div>
                    </div>
                    {render_badge_html("Lowest", "est_low")}
                  </div>
                  <div class="dp-stat-big blue" style="margin:0.35rem 0;">{extremes.lowest_value * 100:.1f}%</div>
                  <div class="dp-card-sub">Lowest numerical estimate across completed assessments.</div>
                </div>
                """
            )
        else:
            render_html(
                """
                <div class="dp-card" style="min-height:215px;">
                  <div class="dp-card-title">Lowest Estimate</div>
                  <div class="dp-stat-big">—</div>
                </div>
                """
            )

    with s3:
        rows_html = []
        for key in ("heart_disease", "diabetes", "breast_cancer"):
            item = result.disease_results[key]
            ico, box_cls = _disease_icon_cls(key)
            if item.success and item.positive_probability is not None:
                b_var = "pos" if item.predicted_class == 1 else "neg"
                b_txt = f"{item.positive_probability * 100:.1f}%"
            else:
                b_var, b_txt = "pending", "Pending"
            rows_html.append(
                f'<div class="dp-status-row">'
                f'<div class="dp-status-left">'
                f'<div class="{box_cls}" style="width:28px;height:28px;border-radius:9px;">{icon_svg(ico, 14)}</div>'
                f'<div><div class="dp-status-name">{escape(item.display_name)}</div>'
                f'<div class="dp-status-meta">{escape("Completed" if item.success else "Needs input")}</div></div></div>'
                f'{render_badge_html(b_txt, b_var)}</div>'
            )
        render_html(
            f"""
            <div class="dp-card" style="min-height:215px;display:flex;flex-direction:column;justify-content:space-between;">
              <div class="dp-card-head" style="margin-bottom:0.45rem;">
                <div class="dp-card-title">Assessment Summary</div>
                {render_badge_html(f"{completed_count}/3 Done", "done" if completed_count == 3 else "in_progress", dot=True)}
              </div>
              <div>{"".join(rows_html)}</div>
            </div>
            """
        )

    # -----------------------------------------------------------------------
    # 2. Combined Probability Comparison (Central Visual)
    # -----------------------------------------------------------------------
    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        render_html(
            f"""
            <div class="dp-card-head" style="margin-bottom:0.15rem;">
              <div class="dp-card-title-row">
                <div class="dp-icon-box">{icon_svg("chart", 18)}</div>
                <div>
                  <div class="dp-card-title">Side-by-Side Comparison</div>
                  <div class="dp-card-sub">Dashed markers show each assessment's threshold · hover for details</div>
                </div>
              </div>
              {render_badge_html("Live Outputs", "blue")}
            </div>
            """
        )
        combined_chart = build_combined_comparison_chart(result)
        if combined_chart is not None:
            st.altair_chart(combined_chart, width="stretch", theme="streamlit")
        else:
            st.error("No assessments completed successfully.")

    # -----------------------------------------------------------------------
    # 3. Three Individual Disease Cards (Donut + Threshold Gauge)
    # -----------------------------------------------------------------------
    render_section_header(
        "layers",
        "Individual Results",
        "Estimated percentages are statistical outputs, not medical diagnoses",
        tone="sky",
    )

    card_cols = st.columns(3, gap="medium")
    for col, key in zip(card_cols, ("heart_disease", "diabetes", "breast_cancer")):
        item = result.disease_results[key]
        ico, box_cls = _disease_icon_cls(key)

        rank_badge = ""
        if key in extremes.highest_keys and key in extremes.lowest_keys:
            rank_badge = render_badge_html("Tied", "blue")
        elif key in extremes.highest_keys:
            rank_badge = render_badge_html("Highest", "est_high")
        elif key in extremes.lowest_keys:
            rank_badge = render_badge_html("Lowest", "est_low")

        with col:
            with st.container(border=True):
                render_html(
                    f"""
                    <div class="dp-card-head" style="margin-bottom:0.2rem;">
                      <div class="dp-card-title-row">
                        <div class="{box_cls}">{icon_svg(ico, 17)}</div>
                        <div class="dp-card-title">{escape(item.display_name)}</div>
                      </div>
                      {rank_badge}
                    </div>
                    """
                )

                if not item.success:
                    st.error("Incomplete or invalid inputs.")
                    with st.expander(f"Items to check ({len(item.errors)})", expanded=True):
                        for err in item.errors:
                            st.write(f"- {err}")
                    continue

                assert item.positive_probability is not None
                assert item.negative_probability is not None

                st.altair_chart(
                    build_disease_donut_chart(item),
                    width="stretch",
                    theme="streamlit",
                )
                st.altair_chart(
                    build_disease_threshold_bullet_chart(item),
                    width="stretch",
                    theme="streamlit",
                )

                cls_var = "pos" if item.predicted_class == 1 else "neg"
                render_html(
                    f"""
                    <div style="display:flex;justify-content:space-between;align-items:center;margin:0.15rem 0 0.55rem 0;">
                      {render_badge_html(item.short_label, cls_var, dot=True)}
                      <span style="font-size:0.78rem;color:#526785;">
                        Neg <strong>{item.negative_probability * 100:.1f}%</strong> · Thr <strong>{item.threshold:.2f}</strong>
                      </span>
                    </div>
                    """
                )

                st.caption(_patient_friendly_summary(item))

                if item.imputed_fields:
                    st.warning("Automatically filled fields: " + ", ".join(item.imputed_fields))
                if item.warnings:
                    with st.expander(f"Notes ({len(item.warnings)})"):
                        for warn in item.warnings:
                            st.caption(f"⚠ {warn}")

    # -----------------------------------------------------------------------
    # 4. Additional Visual Breakdown Row
    # -----------------------------------------------------------------------
    render_section_header(
        "chart",
        "Visual Breakdown",
        "Positive vs. negative split and threshold margin",
        tone="blue",
    )

    a1, a2 = st.columns(2, gap="medium")
    with a1:
        with st.container(border=True):
            render_html(
                f"""
                <div class="dp-card-head" style="margin-bottom:0.15rem;">
                  <div class="dp-card-title">Positive vs. Negative Split</div>
                  {render_badge_html("100% View", "blue")}
                </div>
                """
            )
            stacked = build_positive_negative_stacked_chart(result)
            if stacked is not None:
                st.altair_chart(stacked, width="stretch", theme="streamlit")

    with a2:
        with st.container(border=True):
            render_html(
                f"""
                <div class="dp-card-head" style="margin-bottom:0.15rem;">
                  <div class="dp-card-title">Distance from Threshold</div>
                  {render_badge_html("≥ 0 pp → Positive", "blue")}
                </div>
                """
            )
            margin = build_threshold_margin_chart(result)
            if margin is not None:
                st.altair_chart(margin, width="stretch", theme="streamlit")

    # -----------------------------------------------------------------------
    # 5. Summary Table
    # -----------------------------------------------------------------------
    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        render_html(
            f'<div class="dp-card-head" style="margin-bottom:0.5rem;">'
            f'<div class="dp-card-title">Summary Table</div>'
            f'{render_badge_html("Current Session", "ready")}</div>'
        )
        comp_rows = []
        for key in ("heart_disease", "diabetes", "breast_cancer"):
            item = result.disease_results[key]
            if item.success and item.positive_probability is not None and item.negative_probability is not None:
                rank_flag = "—"
                if key in extremes.highest_keys and key in extremes.lowest_keys:
                    rank_flag = "Tied"
                elif key in extremes.highest_keys:
                    rank_flag = "Highest Est."
                elif key in extremes.lowest_keys:
                    rank_flag = "Lowest Est."

                comp_rows.append({
                    "Health Area": item.display_name,
                    "Classification": item.short_label,
                    "Positive (%)": f"{item.positive_probability * 100:.1f}%",
                    "Negative (%)": f"{item.negative_probability * 100:.1f}%",
                    "Threshold": f"{item.threshold:.2f} ({item.threshold * 100:.0f}%)",
                    "Rank": rank_flag,
                })
            else:
                comp_rows.append({
                    "Health Area": item.display_name,
                    "Classification": "Incomplete",
                    "Positive (%)": "—",
                    "Negative (%)": "—",
                    "Threshold": f"{item.threshold:.2f} ({item.threshold * 100:.0f}%)",
                    "Rank": "—",
                })
        st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")

    # -----------------------------------------------------------------------
    # 6. Action Controls & Expandable Technical Details / Safeguards
    # -----------------------------------------------------------------------
    st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
    b1, b2, b3 = st.columns(3, gap="small")
    with b1:
        if st.button("Edit Patient Info", icon=":material/person:", width="stretch"):
            navigate_to("Patient Information")
            st.rerun()
    with b2:
        if st.button("Edit Assessment", icon=":material/edit:", type="primary", width="stretch"):
            navigate_to("Disease Assessment")
            st.rerun()
    with b3:
        if st.button("New Assessment", icon=":material/restart_alt:", width="stretch"):
            clear_all_inputs()
            navigate_to("Patient Information")
            st.rerun()

    st.markdown("<div style='height:0.45rem;'></div>", unsafe_allow_html=True)

    with st.expander("Technical Details"):
        st.markdown("**Selected Models & Classification Thresholds**")
        info_rows = [
            {
                "Health Area": item.display_name,
                "Model": f"{item.model_name} ({item.classifier_class})",
                "Threshold": f"{item.threshold:.2f} ({item.threshold * 100:.0f}%)",
                "Features": len(item.feature_names),
                "Auto-Filled Fields": len(item.imputed_fields),
            }
            for item in (
                result.disease_results["heart_disease"],
                result.disease_results["diabetes"],
                result.disease_results["breast_cancer"],
            )
        ]
        st.dataframe(pd.DataFrame(info_rows), hide_index=True, width="stretch")
        st.caption(
            "Diabetes uses the improved Balanced SVM pipeline (`models/diabetes_improved_model.joblib`, "
            "saved threshold `0.30`). The original baseline (`models/diabetes_model.joblib`) is preserved "
            "untouched and is not used for predictions. Breast Cancer uses `M = 1` (Malignant), `B = 0` (Benign)."
        )

        st.markdown("**Detailed Model Interpretations**")
        for key in ("heart_disease", "diabetes", "breast_cancer"):
            item = result.disease_results[key]
            if item.success and item.explanation:
                st.caption(f"**{item.display_name}:** {item.explanation}")

        st.markdown("**Hold-Out Test Benchmark Metrics (Reference Only)**")
        perf_chart = build_home_model_performance_chart()
        if perf_chart is not None:
            st.altair_chart(perf_chart, width="stretch", theme="streamlit")

        st.markdown("**Input Feature Audit (Exact Values Passed to Each Model)**")
        for key in ("heart_disease", "diabetes", "breast_cancer"):
            item = result.disease_results[key]
            st.markdown(f"**{item.display_name}** (`{len(item.feature_names)}` features · threshold `{item.threshold:.2f}`)")
            if item.input_dataframe is not None:
                audit_rows = [
                    {
                        "Order": i + 1,
                        "Column": col_name,
                        "Value Passed": (
                            "NaN (imputed)"
                            if pd.isna(item.input_dataframe.iloc[0][col_name])
                            else str(item.input_dataframe.iloc[0][col_name])
                        ),
                        "Dtype": str(item.input_dataframe[col_name].dtype),
                    }
                    for i, col_name in enumerate(item.input_dataframe.columns)
                ]
                st.dataframe(pd.DataFrame(audit_rows), hide_index=True, width="stretch")
            else:
                st.caption("No DataFrame built — validation failed.")

    with st.expander("Medical & Technical Safeguards"):
        st.markdown(
            "- **Educational demonstration only** — outputs are not medical diagnoses.\n"
            "- **Uncalibrated estimates** — percentages come from separate benchmark datasets and are not clinically validated disease risk probabilities.\n"
            "- **Highest estimate ≠ greatest actual medical risk.**\n"
            "- **No medication or treatment advice** — consult a qualified healthcare professional for clinical evaluation."
        )
