"""Bridge between existing ``src/preprocessing.py`` rules and single-patient inference.

Why we do NOT call ``prepare_*_data()`` on every prediction:
    In ``src/preprocessing.py``, ``prepare_heart_data()``, ``prepare_diabetes_data()``,
    and ``prepare_breast_cancer_data()`` load the full CSV datasets from disk and
    return *unfitted* ``ColumnTransformer`` objects. The *fitted* transformers are
    already embedded inside the saved ``.joblib`` pipelines in ``models/``.

What we DO reuse directly:
    1. Exact schema verification against ``src/preprocessing.py`` (read-only helper).
    2. Diabetes invalid-zero replacement (``0 -> np.nan`` for ``Glucose``,
       ``BloodPressure``, ``SkinThickness``, ``Insulin``, and ``BMI``), because
       that transformation happens *outside* the fitted diabetes ``ColumnTransformer``
       in ``prepare_diabetes_data()``.
"""

from dataclasses import dataclass, field
import sys
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from app_components.config import (
    DIABETES_INVALID_ZERO_COLUMNS,
    EXPECTED_FEATURE_NAMES,
    FEATURE_SPECS_BY_DISEASE,
    FeatureSpec,
    SEX_LABEL_TO_CODE,
    SRC_DIR,
)


@dataclass
class ValidationResult:
    """Validation outcome for a disease-specific feature input dictionary."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    missing_fields: List[str] = field(default_factory=list)
    imputed_fields: List[str] = field(default_factory=list)


def _ensure_src_on_path() -> None:
    """Add existing ``src/`` directory to ``sys.path`` without modifying source files.

    Required because ``src/preprocessing.py`` imports ``from data_loader import ...``
    using a bare module name.
    """
    src_str = str(SRC_DIR)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)


def verify_schemas_against_src() -> Dict[str, Dict[str, Any]]:
    """Read-only check confirming app schemas match ``src/preprocessing.py``."""
    _ensure_src_on_path()
    import preprocessing as src_preprocessing  # noqa: E402

    loaders = {
        "heart_disease": src_preprocessing.prepare_heart_data,
        "diabetes": src_preprocessing.prepare_diabetes_data,
        "breast_cancer": src_preprocessing.prepare_breast_cancer_data,
    }

    report: Dict[str, Dict[str, Any]] = {}
    for disease_key, fn in loaders.items():
        X, _, _ = fn()
        src_cols = X.columns.tolist()
        app_cols = EXPECTED_FEATURE_NAMES[disease_key]
        report[disease_key] = {
            "matches": src_cols == app_cols,
            "src_columns": src_cols,
            "app_columns": app_cols,
            "src_dtypes": {col: str(dtype) for col, dtype in X.dtypes.items()},
        }
    return report


def merge_shared_patient_info(
    disease_key: str,
    patient_info: Mapping[str, Any],
    disease_inputs: Mapping[str, Any],
) -> Dict[str, Any]:
    """Return a copy of ``disease_inputs`` populated with applicable shared fields.

    Only genuinely identical patient measurements are shared:
    - ``age`` -> Heart Disease ``age`` and Diabetes ``Age``.
    - ``sex`` -> Heart Disease ``sex`` (0.0 = Female, 1.0 = Male), only when
      explicitly selected as Female or Male.

    Breast Cancer (WDBC) does not use age or sex.
    """
    merged = dict(disease_inputs)

    if disease_key == "heart_disease":
        if patient_info.get("age") is not None:
            merged["age"] = float(patient_info["age"])
        sex_label = patient_info.get("sex")
        if sex_label in SEX_LABEL_TO_CODE:
            merged["sex"] = SEX_LABEL_TO_CODE[sex_label]
    elif disease_key == "diabetes":
        if patient_info.get("age") is not None:
            merged["Age"] = int(patient_info["age"])

    return merged


def _validate_numeric_bounds(spec: FeatureSpec, value: float) -> Tuple[List[str], List[str]]:
    """Validate hard physiological/input bounds and warn on out-of-training-range values."""
    errors: List[str] = []
    warnings: List[str] = []

    if np.isnan(value) or np.isinf(value):
        errors.append(f"{spec.label}: value must be a finite number.")
        return errors, warnings

    if spec.min_value is not None and value < spec.min_value:
        errors.append(f"{spec.label}: value ({value}) is below minimum allowed ({spec.min_value}).")
    if spec.max_value is not None and value > spec.max_value:
        errors.append(f"{spec.label}: value ({value}) exceeds maximum allowed ({spec.max_value}).")

    if not errors:
        # Warn (do not block) if outside observed dataset training range
        if spec.zero_is_missing and value == 0:
            return errors, warnings
        if spec.train_min is not None and value < spec.train_min:
            warnings.append(
                f"{spec.label} ({value}) is below the training dataset range "
                f"({spec.train_min}–{spec.train_max})."
            )
        elif spec.train_max is not None and value > spec.train_max:
            warnings.append(
                f"{spec.label} ({value}) is above the training dataset range "
                f"({spec.train_min}–{spec.train_max})."
            )

    return errors, warnings


def validate_patient_info(patient_info: Mapping[str, Any]) -> ValidationResult:
    """Validate shared patient information before assessment submission."""
    errors: List[str] = []
    warnings: List[str] = []
    missing: List[str] = []

    age = patient_info.get("age")
    if age is None:
        missing.append("Age")
        errors.append("Patient Age is required (used by both Heart Disease and Diabetes models).")
    else:
        try:
            age_num = float(age)
            if age_num < 1 or age_num > 120 or int(age_num) != age_num:
                errors.append("Patient Age must be a whole number between 1 and 120 years.")
            else:
                if age_num < 29 or age_num > 77:
                    warnings.append(
                        f"Age ({int(age_num)}) is outside the Heart Disease training range (29–77 years)."
                    )
                if age_num < 21 or age_num > 81:
                    warnings.append(
                        f"Age ({int(age_num)}) is outside the Diabetes training range (21–81 years)."
                    )
        except (TypeError, ValueError):
            errors.append("Patient Age must be a valid number.")

    sex = patient_info.get("sex")
    if sex is None:
        warnings.append(
            "Biological Sex is not set in Patient Information. You will need to select it inside "
            "the Heart Disease section (or choose Female/Male here to share it automatically)."
        )
    elif sex not in SEX_LABEL_TO_CODE:
        warnings.append(
            "Biological Sex is set to 'Prefer not to say / Other'. The Heart Disease model only "
            "accepts encoded categories 0 (Female) or 1 (Male)."
        )

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        missing_fields=missing,
    )


def validate_and_build_dataframe(
    disease_key: str,
    patient_info: Mapping[str, Any],
    disease_inputs: Mapping[str, Any],
    allow_imputation: bool = False,
    heart_encoder_categories: Optional[Mapping[str, List[float]]] = None,
) -> Tuple[Optional[pd.DataFrame], ValidationResult]:
    """Validate inputs and construct a single-row DataFrame in exact training order.

    No default or synthetic values are ever fabricated. Missing entries either block
    validation (when ``allow_imputation=False``) or are explicitly represented as
    ``np.nan`` so the trained pipeline's ``SimpleImputer`` handles them (when
    ``allow_imputation=True``).
    """
    specs = FEATURE_SPECS_BY_DISEASE[disease_key]
    merged = merge_shared_patient_info(disease_key, patient_info, disease_inputs)

    errors: List[str] = []
    warnings: List[str] = []
    missing_fields: List[str] = []
    imputed_fields: List[str] = []
    row: Dict[str, Any] = {}
    provided_count = 0

    for spec in specs:
        raw_val = merged.get(spec.name)

        if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == ""):
            missing_fields.append(spec.label)
            if allow_imputation:
                row[spec.name] = np.nan
                imputed_fields.append(spec.name)
            else:
                errors.append(f"Missing required field: {spec.label} ({spec.name}).")
            continue

        try:
            num_val = float(raw_val)
        except (TypeError, ValueError):
            errors.append(f"{spec.label} ({spec.name}): invalid numeric value '{raw_val}'.")
            continue

        # Apply Diabetes preprocessing rule from src/preprocessing.py:
        # Zero is not a valid measurement for these 5 columns -> treat as np.nan.
        if (
            disease_key == "diabetes"
            and spec.name in DIABETES_INVALID_ZERO_COLUMNS
            and num_val == 0.0
        ):
            row[spec.name] = np.nan
            imputed_fields.append(spec.name)
            warnings.append(
                f"{spec.label} ({spec.name}) was entered as 0. Matching src/preprocessing.py, "
                "0 is treated as missing and handled by the pipeline's median imputer."
            )
            provided_count += 1
            continue

        if spec.kind == "categorical":
            valid_codes = (
                heart_encoder_categories.get(spec.name)
                if (disease_key == "heart_disease" and heart_encoder_categories)
                else None
            )
            if valid_codes is None:
                valid_codes = [opt_val for opt_val, _ in spec.options]
            if num_val not in valid_codes:
                errors.append(
                    f"{spec.label} ({spec.name}): invalid category {raw_val}. "
                    f"Expected one of {valid_codes}."
                )
                continue
            row[spec.name] = float(num_val)
            provided_count += 1
            continue

        if spec.kind == "int":
            if int(num_val) != num_val:
                errors.append(f"{spec.label} ({spec.name}): must be a whole number.")
                continue
            bound_errors, bound_warnings = _validate_numeric_bounds(spec, num_val)
            errors.extend(bound_errors)
            warnings.extend(bound_warnings)
            row[spec.name] = int(num_val)
            provided_count += 1
            continue

        # Continuous float
        bound_errors, bound_warnings = _validate_numeric_bounds(spec, num_val)
        errors.extend(bound_errors)
        warnings.extend(bound_warnings)
        row[spec.name] = float(num_val)
        provided_count += 1

    # Prevent running a prediction purely on imputed values
    if allow_imputation and provided_count == 0:
        errors.append(
            "At least one real measurement must be provided before running this model "
            "(cannot predict using only imputed values)."
        )

    if allow_imputation and imputed_fields:
        missing_only = [f for f in imputed_fields if f not in DIABETES_INVALID_ZERO_COLUMNS or merged.get(f) is None]
        if missing_only:
            warnings.append(
                "Missing fields passed to the trained pipeline's imputer as NaN: "
                + ", ".join(missing_only)
                + "."
            )

    if errors:
        return None, ValidationResult(
            is_valid=False,
            errors=errors,
            warnings=warnings,
            missing_fields=missing_fields,
            imputed_fields=imputed_fields,
        )

    ordered_columns = [spec.name for spec in specs]
    df = pd.DataFrame([row], columns=ordered_columns)

    # Enforce compatible dtypes matching training datasets
    for spec in specs:
        if disease_key in ("heart_disease", "breast_cancer"):
            df[spec.name] = df[spec.name].astype("float64")
        elif disease_key == "diabetes":
            if spec.kind == "int" and not df[spec.name].isna().any():
                df[spec.name] = df[spec.name].astype("int64")
            else:
                df[spec.name] = df[spec.name].astype("float64")

    return df, ValidationResult(
        is_valid=True,
        errors=[],
        warnings=warnings,
        missing_fields=missing_fields,
        imputed_fields=imputed_fields,
    )


def count_completed_features(
    disease_key: str,
    patient_info: Mapping[str, Any],
    disease_inputs: Mapping[str, Any],
) -> Tuple[int, int]:
    """Return ``(completed_count, total_count)`` for progress display."""
    specs = FEATURE_SPECS_BY_DISEASE[disease_key]
    merged = merge_shared_patient_info(disease_key, patient_info, disease_inputs)
    completed = sum(1 for spec in specs if merged.get(spec.name) is not None)
    return completed, len(specs)
