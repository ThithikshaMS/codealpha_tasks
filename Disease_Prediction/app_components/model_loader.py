"""Model loading and inspection utilities for the Disease Prediction System.

Loads ONLY the three selected trained models:
- Heart Disease:  models/heart_disease_model.joblib
- Diabetes:       models/diabetes_improved_model.joblib (dict artifact)
- Breast Cancer:  models/breast_cancer_model.joblib

The baseline models/diabetes_model.joblib file is intentionally never loaded.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib

from app_components.config import (
    DEFAULT_THRESHOLDS,
    DISEASE_METADATA,
    EXPECTED_FEATURE_NAMES,
    MODEL_PATHS,
)


@dataclass(frozen=True)
class LoadedModel:
    """Container for a loaded model pipeline and its verified metadata."""

    disease_key: str
    display_name: str
    model_path: Path
    pipeline: object
    threshold: float
    model_name: str
    classifier_class: str
    feature_names: Tuple[str, ...]
    pipeline_steps: Tuple[Tuple[str, str], ...]
    artifact_format: str  # "pipeline" or "dict"


def _extract_pipeline_metadata(pipeline: object) -> Tuple[Tuple[str, ...], str, Tuple[Tuple[str, str], ...]]:
    """Inspect a fitted sklearn Pipeline and extract its schema metadata."""
    if not hasattr(pipeline, "predict_proba"):
        raise TypeError("Loaded model object does not implement predict_proba().")

    steps = tuple((name, type(step).__name__) for name, step in getattr(pipeline, "steps", []))
    named_steps = getattr(pipeline, "named_steps", {})
    classifier = named_steps.get("classifier")
    classifier_class = type(classifier).__name__ if classifier is not None else type(pipeline).__name__

    raw_features = getattr(pipeline, "feature_names_in_", None)
    if raw_features is None and "preprocessor" in named_steps:
        raw_features = getattr(named_steps["preprocessor"], "feature_names_in_", None)
    if raw_features is None:
        raise ValueError("Loaded pipeline does not expose feature_names_in_.")

    feature_names = tuple(str(col) for col in raw_features)
    return feature_names, classifier_class, steps


def _load_single_model(disease_key: str, model_path: Path) -> LoadedModel:
    """Load and validate one model file according to its expected format."""
    if not model_path.exists():
        raise FileNotFoundError(f"Required model file not found: {model_path}")

    artifact = joblib.load(model_path)

    if disease_key == "diabetes":
        if not isinstance(artifact, dict):
            raise TypeError(
                f"Expected dictionary artifact for improved diabetes model ({model_path}), "
                f"got {type(artifact).__name__}."
            )
        required_keys = {"pipeline", "threshold", "model_name"}
        missing_keys = required_keys.difference(artifact.keys())
        if missing_keys:
            raise KeyError(
                f"Improved diabetes artifact is missing required keys: {sorted(missing_keys)}"
            )
        pipeline = artifact["pipeline"]
        threshold = float(artifact["threshold"])
        model_name = str(artifact["model_name"])
        artifact_format = "dict"
    else:
        pipeline = artifact
        threshold = float(DEFAULT_THRESHOLDS[disease_key])
        artifact_format = "pipeline"
        model_name = ""

    feature_names, classifier_class, steps = _extract_pipeline_metadata(pipeline)
    if not model_name:
        model_name = classifier_class

    expected = EXPECTED_FEATURE_NAMES[disease_key]
    if list(feature_names) != expected:
        raise ValueError(
            f"Feature mismatch for '{disease_key}'.\n"
            f"Expected: {expected}\n"
            f"Found in pipeline: {list(feature_names)}"
        )

    return LoadedModel(
        disease_key=disease_key,
        display_name=DISEASE_METADATA[disease_key]["display_name"],
        model_path=model_path,
        pipeline=pipeline,
        threshold=threshold,
        model_name=model_name,
        classifier_class=classifier_class,
        feature_names=feature_names,
        pipeline_steps=steps,
        artifact_format=artifact_format,
    )


def load_selected_models() -> Dict[str, LoadedModel]:
    """Load all three selected disease prediction models from disk."""
    models: Dict[str, LoadedModel] = {}
    for disease_key, model_path in MODEL_PATHS.items():
        models[disease_key] = _load_single_model(disease_key, model_path)
    return models


def load_models_cached() -> Tuple[Optional[Dict[str, LoadedModel]], Optional[str]]:
    """Load and cache models inside Streamlit; return (models, error_message)."""
    import streamlit as st

    @st.cache_resource(show_spinner="Loading trained prediction models...")
    def _cached_loader() -> Dict[str, LoadedModel]:
        return load_selected_models()

    try:
        return _cached_loader(), None
    except Exception as exc:  # pragma: no cover - surfaced cleanly in UI
        return None, f"{type(exc).__name__}: {exc}"


def get_heart_encoder_categories(heart_model: LoadedModel) -> Dict[str, List[float]]:
    """Extract learned OneHotEncoder categories from the Heart Disease pipeline."""
    preprocessor = heart_model.pipeline.named_steps.get("preprocessor")
    if preprocessor is None:
        return {}
    cat_transformer = preprocessor.named_transformers_.get("categorical")
    if cat_transformer is None or not hasattr(cat_transformer, "named_steps"):
        return {}
    encoder = cat_transformer.named_steps.get("encoder")
    if encoder is None or not hasattr(encoder, "categories_"):
        return {}

    cat_cols: List[str] = []
    for name, _, cols in preprocessor.transformers_:
        if name == "categorical":
            cat_cols = list(cols)
            break

    return {
        col: [float(v) for v in cats]
        for col, cats in zip(cat_cols, encoder.categories_)
    }
