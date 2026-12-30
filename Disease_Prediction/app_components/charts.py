"""Interactive Altair healthcare analytics visualizations.

All 7 chart builders are preserved with identical signatures and dynamic
data bindings. Uses strictly non-judgmental Navy (#143A6B) and Blue (#2F7FD1)
for model outputs (no red/green risk judgment), and per-disease accents strictly
on the Assessment completion progress chart.
"""

from typing import Dict, List, Optional, Tuple

import altair as alt
import pandas as pd

from app_components.config import DISEASE_ACCENTS, FINAL_PERFORMANCE_CSV
from app_components.inference import DiseasePredictionResult, UnifiedAssessmentResult


# Unified tokens (no red/green judgment on uncalibrated estimates)
COLOR_NAVY = "#143A6B"           # Primary / Positive-class (at or above threshold)
COLOR_BLUE = "#2F7FD1"           # Secondary / Negative-class (below threshold)
COLOR_TEAL_DONE = "#13A38B"      # Completed states ONLY
COLOR_TRACK = "#EBF2FA"          # Soft background track / donut complement
COLOR_THRESHOLD = "#5B6B85"      # Neutral slate-blue dashed threshold tick
COLOR_BORDER = "#DCE6F2"
FONT_FAMILY = "Plus Jakarta Sans, Inter, Segoe UI, sans-serif"


def _extreme_tag(disease_key: str, assessment: UnifiedAssessmentResult) -> str:
    """Return 'Highest', 'Lowest', 'Tied', or 'Middle'."""
    is_high = disease_key in assessment.extremes.highest_keys
    is_low = disease_key in assessment.extremes.lowest_keys
    if is_high and is_low:
        return "Tied"
    if is_high:
        return "Highest"
    if is_low:
        return "Lowest"
    return "Middle"


def _style_chart(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    """Apply crisp white card surface, WCAG-safe text, and zero borders."""
    return (
        chart.configure(background="#FFFFFF")
        .configure_view(stroke=None, fill="#FFFFFF")
        .configure_axis(
            domain=False,
            ticks=False,
            gridColor=COLOR_BORDER,
            gridDash=[3, 3],
            labelColor="#5B6B85",
            titleColor="#172B4D",
            labelFont=FONT_FAMILY,
            titleFont=FONT_FAMILY,
            labelFontSize=11,
            titleFontSize=11,
            titleFontWeight=600,
            titlePadding=10,
        )
        .configure_legend(
            labelColor="#172B4D",
            titleColor="#143A6B",
            labelFont=FONT_FAMILY,
            titleFont=FONT_FAMILY,
            labelFontSize=11,
            titleFontSize=11,
            symbolType="circle",
            symbolSize=95,
            padding=4,
        )
    )


# ---------------------------------------------------------------------------
# 1. Individual Disease Donut Gauge (Positive vs. Negative probability)
# ---------------------------------------------------------------------------

def build_disease_donut_chart(result: DiseasePredictionResult) -> alt.LayerChart:
    """Interactive donut chart using neutral Navy / Blue (no red/green judgment)."""
    assert result.positive_probability is not None
    assert result.negative_probability is not None

    pos_pct = result.positive_probability * 100.0
    neg_pct = result.negative_probability * 100.0
    pos_color = COLOR_NAVY if result.predicted_class == 1 else COLOR_BLUE

    data = pd.DataFrame([
        {
            "Class": "Positive Class (1)",
            "Probability (%)": pos_pct,
            "Color": pos_color,
            "Order": 1,
            "Threshold (%)": result.threshold_pct,
            "Predicted": result.short_label,
        },
        {
            "Class": "Negative Class (0)",
            "Probability (%)": neg_pct,
            "Color": COLOR_TRACK,
            "Order": 2,
            "Threshold (%)": result.threshold_pct,
            "Predicted": result.short_label,
        },
    ])

    arc = (
        alt.Chart(data)
        .mark_arc(innerRadius=64, outerRadius=88, cornerRadius=7, stroke="#FFFFFF", strokeWidth=2)
        .encode(
            theta=alt.Theta("Probability (%):Q", stack=True, scale=alt.Scale(domain=[0, 100])),
            order=alt.Order("Order:Q"),
            color=alt.Color("Color:N", scale=None, legend=None),
            tooltip=[
                alt.Tooltip("Class:N", title="Outcome"),
                alt.Tooltip("Probability (%):Q", title="Estimated (%)", format=".2f"),
                alt.Tooltip("Threshold (%):Q", title="Threshold (%)", format=".0f"),
                alt.Tooltip("Predicted:N", title="Classification"),
            ],
        )
    )

    center_pct = (
        alt.Chart(pd.DataFrame([{"text": f"{pos_pct:.1f}%"}]))
        .mark_text(fontSize=26, fontWeight=800, font=FONT_FAMILY, dy=-6, color=COLOR_NAVY)
        .encode(text="text:N")
    )

    center_sub = (
        alt.Chart(pd.DataFrame([{"text": "Positive Est."}]))
        .mark_text(fontSize=11, fontWeight=600, font=FONT_FAMILY, dy=15, color="#5B6B85")
        .encode(text="text:N")
    )

    return _style_chart(alt.layer(arc, center_pct, center_sub).properties(width="container", height=205))


# ---------------------------------------------------------------------------
# 2. Individual Disease Threshold Bullet Bar
# ---------------------------------------------------------------------------

def build_disease_threshold_bullet_chart(result: DiseasePredictionResult) -> alt.LayerChart:
    """Compact horizontal gauge comparing positive estimate against threshold."""
    assert result.positive_probability is not None

    pos_pct = result.positive_probability * 100.0
    thr_pct = result.threshold_pct
    bar_color = COLOR_NAVY if result.predicted_class == 1 else COLOR_BLUE

    track_df = pd.DataFrame([{"start": 0.0, "end": 100.0, "y": "Prob"}])
    value_df = pd.DataFrame([{
        "start": 0.0,
        "end": pos_pct,
        "y": "Prob",
        "Positive (%)": pos_pct,
        "Negative (%)": result.negative_probability * 100.0 if result.negative_probability is not None else 0.0,
        "Threshold (%)": thr_pct,
        "Class": result.short_label,
    }])
    thr_df = pd.DataFrame([{
        "Threshold (%)": thr_pct,
        "Label": f"Thr: {thr_pct:.0f}%",
        "Disease": result.display_name,
    }])

    x_scale = alt.Scale(domain=[0, 100])

    track = (
        alt.Chart(track_df)
        .mark_bar(size=14, cornerRadius=7, color=COLOR_TRACK)
        .encode(
            x=alt.X("start:Q", scale=x_scale, axis=alt.Axis(title=None, values=[0, 25, 50, 75, 100], format=".0f", grid=False)),
            x2="end:Q",
            y=alt.Y("y:N", axis=None),
        )
    )

    fill = (
        alt.Chart(value_df)
        .mark_bar(size=14, cornerRadius=7, color=bar_color)
        .encode(
            x=alt.X("start:Q", scale=x_scale),
            x2="end:Q",
            y=alt.Y("y:N", axis=None),
            tooltip=[
                alt.Tooltip("Positive (%):Q", title="Positive (%)", format=".2f"),
                alt.Tooltip("Negative (%):Q", title="Negative (%)", format=".2f"),
                alt.Tooltip("Threshold (%):Q", title="Threshold (%)", format=".0f"),
                alt.Tooltip("Class:N", title="Classification"),
            ],
        )
    )

    rule = (
        alt.Chart(thr_df)
        .mark_rule(color=COLOR_THRESHOLD, strokeWidth=2.5, strokeDash=[4, 2])
        .encode(
            x=alt.X("Threshold (%):Q", scale=x_scale),
            tooltip=[
                alt.Tooltip("Disease:N", title="Health Area"),
                alt.Tooltip("Threshold (%):Q", title="Threshold (%)", format=".0f"),
            ],
        )
    )

    thr_text = (
        alt.Chart(thr_df)
        .mark_text(dy=-18, fontSize=10, fontWeight=700, font=FONT_FAMILY, color="#172B4D")
        .encode(
            x=alt.X("Threshold (%):Q", scale=x_scale),
            y=alt.value(26),
            text="Label:N",
        )
    )

    return _style_chart(alt.layer(track, fill, rule, thr_text).properties(width="container", height=62))


# ---------------------------------------------------------------------------
# 3. Combined Positive-Class Probability Comparison Chart
# ---------------------------------------------------------------------------

def build_combined_comparison_chart(assessment: UnifiedAssessmentResult) -> Optional[alt.LayerChart]:
    """Prominent horizontal bar chart comparing positive-class estimates."""
    rows: List[Dict[str, object]] = []
    for key in ("heart_disease", "diabetes", "breast_cancer"):
        res = assessment.disease_results[key]
        if not res.success or res.positive_probability is None:
            continue
        tag = _extreme_tag(key, assessment)
        pos_pct = res.positive_probability * 100.0
        neg_pct = (res.negative_probability or 0.0) * 100.0
        label_suffix = f"  ·  {tag.upper()}" if tag in ("Highest", "Lowest", "Tied") else ""
        label_color = COLOR_NAVY if tag == "Highest" else ("#1F5FA6" if tag == "Lowest" else "#5B6B85")
        rows.append({
            "Disease": res.display_name,
            "Positive (%)": pos_pct,
            "Negative (%)": neg_pct,
            "Threshold (%)": res.threshold_pct,
            "Margin (pp)": pos_pct - res.threshold_pct,
            "Assigned Class": res.short_label,
            "Position": tag,
            "Status Label": "Positive Class (1)" if res.predicted_class == 1 else "Negative Class (0)",
            "Text Label": f"{pos_pct:.1f}%{label_suffix}",
            "Label Color": label_color,
            "Threshold Text": f"Thr {res.threshold_pct:.0f}%",
        })

    if not rows:
        return None

    df = pd.DataFrame(rows)
    y_order = [r["Disease"] for r in rows]
    x_scale = alt.Scale(domain=[0, 122])

    track_df = pd.DataFrame([{"Disease": r["Disease"], "start": 0.0, "end": 100.0} for r in rows])
    track = (
        alt.Chart(track_df)
        .mark_bar(size=36, cornerRadius=10, color=COLOR_TRACK)
        .encode(
            x=alt.X(
                "start:Q",
                scale=x_scale,
                axis=alt.Axis(title="Estimated Positive Probability (%)", values=[0, 20, 40, 60, 80, 100]),
            ),
            x2="end:Q",
            y=alt.Y(
                "Disease:N",
                sort=y_order,
                axis=alt.Axis(title=None, labelFontSize=13, labelFontWeight=700, labelColor="#172B4D", labelPadding=10, grid=False),
            ),
        )
    )

    bars = (
        alt.Chart(df)
        .mark_bar(size=36, cornerRadius=10)
        .encode(
            x=alt.X("Positive (%):Q", scale=x_scale),
            y=alt.Y("Disease:N", sort=y_order),
            color=alt.Color(
                "Status Label:N",
                scale=alt.Scale(
                    domain=["Positive Class (1)", "Negative Class (0)"],
                    range=[COLOR_NAVY, COLOR_BLUE],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("Disease:N", title="Health Area"),
                alt.Tooltip("Positive (%):Q", title="Positive (%)", format=".2f"),
                alt.Tooltip("Negative (%):Q", title="Negative (%)", format=".2f"),
                alt.Tooltip("Threshold (%):Q", title="Threshold (%)", format=".0f"),
                alt.Tooltip("Margin (pp):Q", title="Margin (pp)", format="+.2f"),
                alt.Tooltip("Assigned Class:N", title="Classification"),
                alt.Tooltip("Position:N", title="Rank"),
            ],
        )
    )

    thr_ticks = (
        alt.Chart(df)
        .mark_tick(thickness=3.5, size=46, color=COLOR_THRESHOLD)
        .encode(
            x=alt.X("Threshold (%):Q", scale=x_scale),
            y=alt.Y("Disease:N", sort=y_order),
            tooltip=[
                alt.Tooltip("Disease:N", title="Health Area"),
                alt.Tooltip("Threshold (%):Q", title="Threshold (%)", format=".0f"),
            ],
        )
    )

    thr_labels = (
        alt.Chart(df)
        .mark_text(dy=-28, fontSize=10, fontWeight=700, font=FONT_FAMILY, color="#172B4D")
        .encode(
            x=alt.X("Threshold (%):Q", scale=x_scale),
            y=alt.Y("Disease:N", sort=y_order),
            text="Threshold Text:N",
        )
    )

    value_labels = (
        alt.Chart(df)
        .mark_text(align="left", dx=9, fontSize=12, fontWeight=700, font=FONT_FAMILY)
        .encode(
            x=alt.X("Positive (%):Q", scale=x_scale),
            y=alt.Y("Disease:N", sort=y_order),
            text="Text Label:N",
            color=alt.Color("Label Color:N", scale=None, legend=None),
        )
    )

    return _style_chart(alt.layer(track, bars, thr_ticks, thr_labels, value_labels).properties(width="container", height=265))


# ---------------------------------------------------------------------------
# 4. Positive vs. Negative Probability 100% Stacked Comparison
# ---------------------------------------------------------------------------

def build_positive_negative_stacked_chart(assessment: UnifiedAssessmentResult) -> Optional[alt.Chart]:
    """100% stacked horizontal bar chart comparing Positive vs. Negative estimates."""
    rows: List[Dict[str, object]] = []
    order = []
    for key in ("heart_disease", "diabetes", "breast_cancer"):
        res = assessment.disease_results[key]
        if not res.success or res.positive_probability is None or res.negative_probability is None:
            continue
        order.append(res.display_name)
        rows.append({
            "Disease": res.display_name,
            "Outcome": "Positive Class (1)",
            "Probability (%)": res.positive_probability * 100.0,
            "Order": 1,
            "Threshold (%)": res.threshold_pct,
            "Assigned": res.short_label,
        })
        rows.append({
            "Disease": res.display_name,
            "Outcome": "Negative Class (0)",
            "Probability (%)": res.negative_probability * 100.0,
            "Order": 2,
            "Threshold (%)": res.threshold_pct,
            "Assigned": res.short_label,
        })

    if not rows:
        return None

    df = pd.DataFrame(rows)
    chart = (
        alt.Chart(df)
        .mark_bar(size=30, cornerRadius=4, stroke="#FFFFFF", strokeWidth=1.5)
        .encode(
            x=alt.X("Probability (%):Q", stack="zero", scale=alt.Scale(domain=[0, 100]), axis=alt.Axis(title="Split (%)", values=[0, 25, 50, 75, 100])),
            y=alt.Y("Disease:N", sort=order, axis=alt.Axis(title=None, labelFontSize=12, labelFontWeight=600, grid=False)),
            order=alt.Order("Order:Q"),
            color=alt.Color(
                "Outcome:N",
                scale=alt.Scale(
                    domain=["Positive Class (1)", "Negative Class (0)"],
                    range=[COLOR_NAVY, COLOR_BLUE],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Disease:N", title="Health Area"),
                alt.Tooltip("Outcome:N", title="Outcome"),
                alt.Tooltip("Probability (%):Q", title="Estimated (%)", format=".2f"),
                alt.Tooltip("Threshold (%):Q", title="Threshold (%)", format=".0f"),
                alt.Tooltip("Assigned:N", title="Classification"),
            ],
        )
        .properties(width="container", height=225)
    )
    return _style_chart(chart)


# ---------------------------------------------------------------------------
# 5. Decision Margin vs. Classification Threshold Chart
# ---------------------------------------------------------------------------

def build_threshold_margin_chart(assessment: UnifiedAssessmentResult) -> Optional[alt.LayerChart]:
    """Diverging bar chart showing (Positive % - Threshold %) in percentage points."""
    rows: List[Dict[str, object]] = []
    order = []
    for key in ("heart_disease", "diabetes", "breast_cancer"):
        res = assessment.disease_results[key]
        if not res.success or res.positive_probability is None:
            continue
        order.append(res.display_name)
        margin = (res.positive_probability - res.threshold) * 100.0
        rows.append({
            "Disease": res.display_name,
            "Margin (pp)": margin,
            "Positive (%)": res.positive_probability * 100.0,
            "Threshold (%)": res.threshold_pct,
            "Direction": "At / Above Threshold" if margin >= 0 else "Below Threshold",
            "Label": f"{margin:+.1f} pp",
        })

    if not rows:
        return None

    df = pd.DataFrame(rows)
    max_abs = max(25.0, float(df["Margin (pp)"].abs().max()) + 20.0)
    x_scale = alt.Scale(domain=[-max_abs, max_abs])

    bars = (
        alt.Chart(df)
        .mark_bar(size=28, cornerRadius=6)
        .encode(
            x=alt.X("Margin (pp):Q", scale=x_scale, axis=alt.Axis(title="Distance from Threshold (pp)")),
            y=alt.Y("Disease:N", sort=order, axis=alt.Axis(title=None, labelFontSize=12, labelFontWeight=600, grid=False)),
            color=alt.Color(
                "Direction:N",
                scale=alt.Scale(
                    domain=["At / Above Threshold", "Below Threshold"],
                    range=[COLOR_NAVY, COLOR_BLUE],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Disease:N", title="Health Area"),
                alt.Tooltip("Positive (%):Q", title="Positive (%)", format=".2f"),
                alt.Tooltip("Threshold (%):Q", title="Threshold (%)", format=".0f"),
                alt.Tooltip("Margin (pp):Q", title="Margin (pp)", format="+.2f"),
            ],
        )
    )

    zero_line = (
        alt.Chart(pd.DataFrame([{"x": 0.0}]))
        .mark_rule(color=COLOR_THRESHOLD, strokeWidth=2.2, strokeDash=[4, 3])
        .encode(x=alt.X("x:Q", scale=x_scale))
    )

    pos_labels = (
        alt.Chart(df[df["Margin (pp)"] >= 0])
        .mark_text(align="left", dx=6, fontSize=11, fontWeight=700, font=FONT_FAMILY, color=COLOR_NAVY)
        .encode(
            x=alt.X("Margin (pp):Q", scale=x_scale),
            y=alt.Y("Disease:N", sort=order),
            text="Label:N",
        )
    )
    neg_labels = (
        alt.Chart(df[df["Margin (pp)"] < 0])
        .mark_text(align="right", dx=-6, fontSize=11, fontWeight=700, font=FONT_FAMILY, color="#1F5FA6")
        .encode(
            x=alt.X("Margin (pp):Q", scale=x_scale),
            y=alt.Y("Disease:N", sort=order),
            text="Label:N",
        )
    )

    return _style_chart(alt.layer(bars, zero_line, pos_labels, neg_labels).properties(width="container", height=225))


# ---------------------------------------------------------------------------
# 6. Technical Details Benchmark Chart (Read-only CSV)
# ---------------------------------------------------------------------------

def build_home_model_performance_chart() -> Optional[alt.Chart]:
    """Interactive grouped bar chart from existing read-only evaluation CSV."""
    if not FINAL_PERFORMANCE_CSV.exists():
        return None

    df = pd.read_csv(FINAL_PERFORMANCE_CSV)
    metric_cols = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    if not all(col in df.columns for col in ["Disease", *metric_cols]):
        return None

    melted = df.melt(
        id_vars=["Disease", "Threshold"] if "Threshold" in df.columns else ["Disease"],
        value_vars=metric_cols,
        var_name="Metric",
        value_name="Score",
    )
    melted["Score (%)"] = melted["Score"] * 100.0

    chart = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=22)
        .encode(
            x=alt.X("Disease:N", axis=alt.Axis(title=None, labelAngle=0, labelFontSize=12, labelFontWeight=700, labelColor="#172B4D", grid=False)),
            xOffset=alt.XOffset("Metric:N", sort=metric_cols),
            y=alt.Y("Score (%):Q", scale=alt.Scale(domain=[0, 105]), axis=alt.Axis(title="Test Score (%)", values=[0, 25, 50, 75, 100])),
            color=alt.Color(
                "Metric:N",
                sort=metric_cols,
                scale=alt.Scale(
                    domain=metric_cols,
                    range=["#143A6B", "#1F5FA6", "#2F7FD1", "#65A8E5", "#9DC9F0"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Disease:N", title="Disease"),
                alt.Tooltip("Metric:N", title="Test Metric"),
                alt.Tooltip("Score (%):Q", title="Score (%)", format=".1f"),
            ],
        )
        .properties(width="container", height=275)
    )
    return _style_chart(chart)


# ---------------------------------------------------------------------------
# 7. Assessment Page — Live Feature Completion Chart (per-disease accents + teal done)
# ---------------------------------------------------------------------------

def build_completion_progress_chart(completion_items: List[Tuple[str, int, int]]) -> alt.LayerChart:
    """Horizontal completion chart using per-disease accents (progress) & teal (done)."""
    label_to_accent = {
        "Heart Disease": DISEASE_ACCENTS["heart_disease"],
        "Diabetes": DISEASE_ACCENTS["diabetes"],
        "Breast Cancer": DISEASE_ACCENTS["breast_cancer"],
    }
    rows = []
    order = []
    for label, done, total in completion_items:
        order.append(label)
        pct = (done / total * 100.0) if total else 0.0
        bar_color = COLOR_TEAL_DONE if pct >= 100.0 else label_to_accent.get(label, COLOR_BLUE)
        rows.append({
            "Disease": label,
            "Completed": done,
            "Total": total,
            "Percent (%)": pct,
            "Label": f"{done}/{total}  ({pct:.0f}%)",
            "BarColor": bar_color,
        })

    df = pd.DataFrame(rows)
    track_df = pd.DataFrame([{"Disease": r["Disease"], "start": 0.0, "end": 100.0} for r in rows])
    x_scale = alt.Scale(domain=[0, 124])

    track = (
        alt.Chart(track_df)
        .mark_bar(size=20, cornerRadius=8, color=COLOR_TRACK)
        .encode(
            x=alt.X("start:Q", scale=x_scale, axis=alt.Axis(title=None, values=[0, 25, 50, 75, 100])),
            x2="end:Q",
            y=alt.Y("Disease:N", sort=order, axis=alt.Axis(title=None, labelFontSize=12, labelFontWeight=700, grid=False)),
        )
    )

    fill = (
        alt.Chart(df)
        .mark_bar(size=20, cornerRadius=8)
        .encode(
            x=alt.X("Percent (%):Q", scale=x_scale),
            y=alt.Y("Disease:N", sort=order),
            color=alt.Color("BarColor:N", scale=None, legend=None),
            tooltip=[
                alt.Tooltip("Disease:N", title="Assessment"),
                alt.Tooltip("Completed:Q", title="Fields Entered"),
                alt.Tooltip("Total:Q", title="Total Fields"),
                alt.Tooltip("Percent (%):Q", title="Completion (%)", format=".1f"),
            ],
        )
    )

    labels = (
        alt.Chart(df)
        .mark_text(align="left", dx=8, fontSize=11, fontWeight=700, font=FONT_FAMILY, color="#172B4D")
        .encode(
            x=alt.X("Percent (%):Q", scale=x_scale),
            y=alt.Y("Disease:N", sort=order),
            text="Label:N",
        )
    )

    return _style_chart(alt.layer(track, fill, labels).properties(width="container", height=138))
