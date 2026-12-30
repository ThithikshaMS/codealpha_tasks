"""Unified inference runner for the three selected disease prediction models.

Each model is executed independently on its own validated, exact-order
single-row DataFrame. Positive and negative class probabilities from
``predict_proba()`` are strictly validated to lie within [0, 1].
"""

from dataclasses import dataclass, field
from datetime import datetime
import math
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from app_components.config import DISEASE_METADATA
from app_components.model_loader import LoadedModel, get_heart_encoder_categories
from app_components.preprocessing_bridge import validate_and_build_dataframe


@dataclass
class DiseasePredictionResult:
    """Structured prediction output for a single disease model."""

    disease_key: str
    display_name: str
    model_name: str
    classifier_class: str
    threshold: float
    probability: Optional[float] = None  # Alias kept for positive-class probability
    positive_probability: Optional[float] = None
    negative_probability: Optional[float] = None
    predicted_class: Optional[int] = None
    predicted_label: str = ""
    short_label: str = ""
    explanation: str = ""
    feature_names: List[str] = field(default_factory=list)
    input_dataframe: Optional[pd.DataFrame] = None
    imputed_fields: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    success: bool = False

    @property
    def positive_pct(self) -> Optional[float]:
        return self.positive_probability * 100.0 if self.positive_probability is not None else None

    @property
    def negative_pct(self) -> Optional[float]:
        return self.negative_probability * 100.0 if self.negative_probability is not None else None

    @property
    def threshold_pct(self) -> float:
        return self.threshold * 100.0

    @property
    def threshold_margin_pct(self) -> Optional[float]:
        if self.positive_probability is None:
            return None
        return (self.positive_probability - self.threshold) * 100.0


@dataclass
class ProbabilityExtremes:
    """Dynamically computed highest and lowest estimated model probabilities."""

    highest_keys: List[str] = field(default_factory=list)
    highest_value: Optional[float] = None
    lowest_keys: List[str] = field(default_factory=list)
    lowest_value: Optional[float] = None


@dataclass
class UnifiedAssessmentResult:
    """Container for a full three-disease assessment submission."""

    submitted_at: str
    patient_summary: Dict[str, Any]
    disease_results: Dict[str, DiseasePredictionResult]
    extremes: ProbabilityExtremes = field(default_factory=ProbabilityExtremes)


def _build_explanation(
    disease_key: str,
    positive_prob: float,
    negative_prob: float,
    threshold: float,
    predicted_class: int,
) -> str:
    """Return a concise, medically responsible explanation of one model output."""
    pos_pct = positive_prob * 100.0
    neg_pct = negative_prob * 100.0
    thr_pct = threshold * 100.0
    cmp_word = "at or above" if predicted_class == 1 else "below"

    if disease_key == "heart_disease":
        outcome_phrase = (
            "class 1 (heart disease indicated in the Cleveland training label definition)"
            if predicted_class == 1
            else "class 0 (no heart disease indicated in the Cleveland training label definition)"
        )
        return (
            f"The Logistic Regression model estimated a {pos_pct:.1f}% positive-class probability "
            f"({neg_pct:.1f}% negative-class). Because {pos_pct:.1f}% is {cmp_word} the "
            f"{threshold:.2f} ({thr_pct:.0f}%) classification threshold, it assigns {outcome_phrase}. "
            "This is a statistical model output, not a clinical diagnosis."
        )

    if disease_key == "diabetes":
        outcome_phrase = "class 1 (positive)" if predicted_class == 1 else "class 0 (negative)"
        return (
            f"The Balanced SVM model estimated a {pos_pct:.1f}% positive-class probability "
            f"({neg_pct:.1f}% negative-class). Note the distinction between probability and threshold: "
            f"this model uses its saved classification threshold of {threshold:.2f} ({thr_pct:.0f}%), "
            f"chosen during validation to prioritize recall. Because {pos_pct:.1f}% is {cmp_word} "
            f"{thr_pct:.0f}%, the model assigns {outcome_phrase}. "
            "This is a research model estimate, not a clinical diagnosis."
        )

    # Breast Cancer — explicitly reference M = 1, B = 0 mapping
    outcome_phrase = (
        "class 1 — Malignant (M = 1)"
        if predicted_class == 1
        else "class 0 — Benign (B = 0)"
    )
    return (
        f"In the WDBC dataset mapping (M = 1 Malignant, B = 0 Benign), the Logistic Regression "
        f"model estimated a {pos_pct:.1f}% probability for class 1 (Malignant) and {neg_pct:.1f}% "
        f"for class 0 (Benign). Because {pos_pct:.1f}% is {cmp_word} the {threshold:.2f} "
        f"({thr_pct:.0f}%) classification threshold, it assigns {outcome_phrase}. "
        "This estimate is for educational demonstration only and is not a pathology diagnosis."
    )


def compute_probability_extremes(
    disease_results: Mapping[str, DiseasePredictionResult],
) -> ProbabilityExtremes:
    """Dynamically determine highest and lowest positive-class model estimates."""
    valid = [
        (key, res.positive_probability)
        for key, res in disease_results.items()
        if res.success and res.positive_probability is not None
    ]
    if not valid:
        return ProbabilityExtremes()

    max_val = max(prob for _, prob in valid)
    min_val = min(prob for _, prob in valid)
    tol = 1e-12

    highest_keys = [key for key, prob in valid if math.isclose(prob, max_val, abs_tol=tol)]
    lowest_keys = [key for key, prob in valid if math.isclose(prob, min_val, abs_tol=tol)]

    return ProbabilityExtremes(
        highest_keys=highest_keys,
        highest_value=max_val,
        lowest_keys=lowest_keys,
        lowest_value=min_val,
    )


def _extract_binary_probabilities(pipeline: object, df: pd.DataFrame) -> tuple[float, float]:
    """Call ``predict_proba`` safely and map probabilities using ``classes_``."""
    probs_matrix = pipeline.predict_proba(df)
    if probs_matrix is None or len(probs_matrix) != 1 or len(probs_matrix[0]) != 2:
        raise ValueError("Expected binary predict_proba output of shape (1, 2).")

    row_probs = probs_matrix[0]
    classes = list(getattr(pipeline, "classes_", [0, 1]))
    if 0 in classes and 1 in classes:
        neg_idx = classes.index(0)
        pos_idx = classes.index(1)
    else:
        neg_idx, pos_idx = 0, 1

    neg_prob = float(row_probs[neg_idx])
    pos_prob = float(row_probs[pos_idx])

    if not (np.isfinite(neg_prob) and np.isfinite(pos_prob)):
        raise ValueError("Model returned non-finite probability values.")
    if not (0.0 <= neg_prob <= 1.0 and 0.0 <= pos_prob <= 1.0):
        raise ValueError(
            f"Model returned probabilities outside [0, 1]: neg={neg_prob}, pos={pos_prob}."
        )
    if not math.isclose(neg_prob + pos_prob, 1.0, abs_tol=1e-5):
        raise ValueError(
            f"Binary class probabilities do not sum to 1 (sum={neg_prob + pos_prob:.6f})."
        )

    return neg_prob, pos_prob


def run_single_prediction(
    loaded_model: LoadedModel,
    patient_info: Mapping[str, Any],
    disease_inputs: Mapping[str, Any],
    allow_imputation: bool = False,
) -> DiseasePredictionResult:
    """Validate inputs and run one loaded model pipeline with its stored threshold."""
    disease_key = loaded_model.disease_key
    meta = DISEASE_METADATA[disease_key]

    heart_categories = (
        get_heart_encoder_categories(loaded_model)
        if disease_key == "heart_disease"
        else None
    )

    df, validation = validate_and_build_dataframe(
        disease_key=disease_key,
        patient_info=patient_info,
        disease_inputs=disease_inputs,
        allow_imputation=allow_imputation,
        heart_encoder_categories=heart_categories,
    )

    if not validation.is_valid or df is None:
        return DiseasePredictionResult(
            disease_key=disease_key,
            display_name=loaded_model.display_name,
            model_name=loaded_model.model_name,
            classifier_class=loaded_model.classifier_class,
            threshold=loaded_model.threshold,
            feature_names=list(loaded_model.feature_names),
            imputed_fields=validation.imputed_fields,
            warnings=validation.warnings,
            errors=validation.errors,
            success=False,
        )

    try:
        neg_prob, pos_prob = _extract_binary_probabilities(loaded_model.pipeline, df)
    except Exception as exc:  # pragma: no cover - defensive runtime safeguard
        return DiseasePredictionResult(
            disease_key=disease_key,
            display_name=loaded_model.display_name,
            model_name=loaded_model.model_name,
            classifier_class=loaded_model.classifier_class,
            threshold=loaded_model.threshold,
            feature_names=list(loaded_model.feature_names),
            input_dataframe=df.copy(),
            imputed_fields=validation.imputed_fields,
            warnings=validation.warnings,
            errors=[f"Model inference failed: {type(exc).__name__}: {exc}"],
            success=False,
        )

    predicted_class = int(pos_prob >= loaded_model.threshold)
    predicted_label = (
        meta["positive_label"] if predicted_class == 1 else meta["negative_label"]
    )
    short_label = (
        meta["short_positive"] if predicted_class == 1 else meta["short_negative"]
    )
    explanation = _build_explanation(
        disease_key=disease_key,
        positive_prob=pos_prob,
        negative_prob=neg_prob,
        threshold=loaded_model.threshold,
        predicted_class=predicted_class,
    )

    return DiseasePredictionResult(
        disease_key=disease_key,
        display_name=loaded_model.display_name,
        model_name=loaded_model.model_name,
        classifier_class=loaded_model.classifier_class,
        threshold=loaded_model.threshold,
        probability=pos_prob,
        positive_probability=pos_prob,
        negative_probability=neg_prob,
        predicted_class=predicted_class,
        predicted_label=predicted_label,
        short_label=short_label,
        explanation=explanation,
        feature_names=list(df.columns),
        input_dataframe=df.copy(),
        imputed_fields=validation.imputed_fields,
        warnings=validation.warnings,
        errors=[],
        success=True,
    )


def run_unified_assessment(
    models: Mapping[str, LoadedModel],
    patient_info: Mapping[str, Any],
    inputs_by_disease: Mapping[str, Mapping[str, Any]],
    allow_imputation_by_disease: Optional[Mapping[str, bool]] = None,
) -> UnifiedAssessmentResult:
    """Run all three selected disease prediction models independently in one session."""
    allow_map = allow_imputation_by_disease or {}
    disease_results: Dict[str, DiseasePredictionResult] = {}

    for disease_key in ("heart_disease", "diabetes", "breast_cancer"):
        model = models[disease_key]
        disease_inputs = inputs_by_disease.get(disease_key, {})
        allow_imputation = bool(allow_map.get(disease_key, False))
        disease_results[disease_key] = run_single_prediction(
            loaded_model=model,
            patient_info=patient_info,
            disease_inputs=disease_inputs,
            allow_imputation=allow_imputation,
        )

    patient_summary = {
        "patient_ref": (patient_info.get("patient_ref") or "").strip(),
        "age": patient_info.get("age"),
        "sex": patient_info.get("sex"),
    }

    extremes = compute_probability_extremes(disease_results)

    return UnifiedAssessmentResult(
        submitted_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        patient_summary=patient_summary,
        disease_results=disease_results,
        extremes=extremes,
    )
