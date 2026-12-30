"""Central configuration, model registry, and exact feature schemas.

All feature names and ordering match the saved scikit-learn pipelines in
``models/`` and the existing definitions in ``src/preprocessing.py`` and
``src/data_loader.py``.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
MODEL_DIR = BASE_DIR / "models"


# ---------------------------------------------------------------------------
# Selected models (DO NOT reference models/diabetes_model.joblib for inference)
# ---------------------------------------------------------------------------

MODEL_PATHS: Dict[str, Path] = {
    "heart_disease": MODEL_DIR / "heart_disease_model.joblib",
    "diabetes": MODEL_DIR / "diabetes_improved_model.joblib",
    "breast_cancer": MODEL_DIR / "breast_cancer_model.joblib",
}

DEFAULT_THRESHOLDS: Dict[str, float] = {
    "heart_disease": 0.50,
    "diabetes": 0.30,  # Overridden by stored artifact["threshold"] on load
    "breast_cancer": 0.50,
}

# Columns treated as missing (0 -> np.nan) in src/preprocessing.py:prepare_diabetes_data
DIABETES_INVALID_ZERO_COLUMNS: Tuple[str, ...] = (
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
)

# Visual-only per-disease accents (icons and progress bars only — NOT used to judge results)
DISEASE_ACCENTS: Dict[str, str] = {
    "heart_disease": "#C84B7A",   # Muted rose-berry
    "diabetes": "#B96A1E",        # Warm bronze-amber
    "breast_cancer": "#6D54B5",   # Refined soft plum-violet
}

# Dataset display metadata
DISEASE_METADATA: Dict[str, Dict[str, str]] = {
    "heart_disease": {
        "display_name": "Heart Disease",
        "positive_label": "Positive Class (1 — Heart Disease Indicated)",
        "negative_label": "Negative Class (0 — No Heart Disease Indicated)",
        "short_positive": "Positive (1)",
        "short_negative": "Negative (0)",
        "target_description": "Binary classification from Cleveland dataset (num > 0 -> 1, num == 0 -> 0).",
        "dataset_note": "UCI Cleveland Heart Disease (303 records, 13 clinical features).",
    },
    "diabetes": {
        "display_name": "Diabetes",
        "positive_label": "Positive Class (1 — Diabetes Indicated)",
        "negative_label": "Negative Class (0 — No Diabetes Indicated)",
        "short_positive": "Positive (1)",
        "short_negative": "Negative (0)",
        "target_description": "Binary Outcome classification using stored threshold (0.30).",
        "dataset_note": "Pima Indians Diabetes Dataset (768 records, 8 clinical features).",
    },
    "breast_cancer": {
        "display_name": "Breast Cancer",
        "positive_label": "Positive Class (1 — Malignant / M)",
        "negative_label": "Negative Class (0 — Benign / B)",
        "short_positive": "Malignant (1)",
        "short_negative": "Benign (0)",
        "target_description": "Binary diagnosis classification from WDBC (M = 1, B = 0).",
        "dataset_note": "Wisconsin Diagnostic Breast Cancer (569 records, 30 tumour features).",
    },
}

# Read-only reference path to existing evaluation metrics for Home analytics visual
FINAL_PERFORMANCE_CSV: Path = BASE_DIR / "results" / "visualizations" / "final_performance_comparison.csv"


# ---------------------------------------------------------------------------
# Feature specification dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FeatureSpec:
    """Metadata describing a single input feature expected by a model."""

    name: str
    label: str
    kind: str  # "float", "int", or "categorical"
    unit: str = ""
    help_text: str = ""
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    train_min: Optional[float] = None
    train_max: Optional[float] = None
    step: float = 0.01
    fmt: str = "%.2f"
    placeholder: str = "Enter value"
    group: str = "General"
    options: List[Tuple[float, str]] = field(default_factory=list)
    zero_is_missing: bool = False
    shared_from: Optional[str] = None  # e.g., "age" or "sex"


# ---------------------------------------------------------------------------
# 1. Heart Disease (Cleveland) — exact order of 13 features
# ---------------------------------------------------------------------------

HEART_FEATURE_SPECS: List[FeatureSpec] = [
    FeatureSpec(
        name="age",
        label="Age",
        kind="float",
        unit="years",
        help_text="Shared from Patient Information. Training range: 29–77 years.",
        min_value=1.0,
        max_value=120.0,
        train_min=29.0,
        train_max=77.0,
        step=1.0,
        fmt="%.0f",
        shared_from="age",
    ),
    FeatureSpec(
        name="sex",
        label="Biological Sex",
        kind="categorical",
        help_text="Shared from Patient Information when Female or Male is selected (0 = Female, 1 = Male).",
        options=[(0.0, "Female (0)"), (1.0, "Male (1)")],
        shared_from="sex",
    ),
    FeatureSpec(
        name="cp",
        label="Chest Pain Type (cp)",
        kind="categorical",
        help_text="Cleveland chest pain classification code (1–4).",
        options=[
            (1.0, "1 — Typical angina"),
            (2.0, "2 — Atypical angina"),
            (3.0, "3 — Non-anginal pain"),
            (4.0, "4 — Asymptomatic"),
        ],
    ),
    FeatureSpec(
        name="trestbps",
        label="Resting Blood Pressure (trestbps)",
        kind="float",
        unit="mm Hg",
        help_text="Resting systolic blood pressure on admission. Training range: 94–200 mm Hg.",
        min_value=40.0,
        max_value=300.0,
        train_min=94.0,
        train_max=200.0,
        step=1.0,
        fmt="%.0f",
        placeholder="e.g., 120",
    ),
    FeatureSpec(
        name="chol",
        label="Serum Cholesterol (chol)",
        kind="float",
        unit="mg/dL",
        help_text="Serum cholesterol level. Training range: 126–564 mg/dL.",
        min_value=50.0,
        max_value=800.0,
        train_min=126.0,
        train_max=564.0,
        step=1.0,
        fmt="%.0f",
        placeholder="e.g., 200",
    ),
    FeatureSpec(
        name="fbs",
        label="Fasting Blood Sugar > 120 mg/dL (fbs)",
        kind="categorical",
        help_text="Whether fasting blood sugar exceeds 120 mg/dL.",
        options=[
            (0.0, "No — ≤ 120 mg/dL (0)"),
            (1.0, "Yes — > 120 mg/dL (1)"),
        ],
    ),
    FeatureSpec(
        name="restecg",
        label="Resting ECG Result (restecg)",
        kind="categorical",
        help_text="Resting electrocardiographic measurement code (0–2).",
        options=[
            (0.0, "0 — Normal"),
            (1.0, "1 — ST-T wave abnormality"),
            (2.0, "2 — Probable/definite LV hypertrophy"),
        ],
    ),
    FeatureSpec(
        name="thalach",
        label="Max Heart Rate Achieved (thalach)",
        kind="float",
        unit="bpm",
        help_text="Maximum heart rate achieved during exercise. Training range: 71–202 bpm.",
        min_value=30.0,
        max_value=250.0,
        train_min=71.0,
        train_max=202.0,
        step=1.0,
        fmt="%.0f",
        placeholder="e.g., 150",
    ),
    FeatureSpec(
        name="exang",
        label="Exercise-Induced Angina (exang)",
        kind="categorical",
        help_text="Whether angina was induced by exercise.",
        options=[
            (0.0, "No (0)"),
            (1.0, "Yes (1)"),
        ],
    ),
    FeatureSpec(
        name="oldpeak",
        label="ST Depression (oldpeak)",
        kind="float",
        unit="mm",
        help_text="ST depression induced by exercise relative to rest. Training range: 0.0–6.2.",
        min_value=0.0,
        max_value=15.0,
        train_min=0.0,
        train_max=6.2,
        step=0.1,
        fmt="%.1f",
        placeholder="e.g., 1.0",
    ),
    FeatureSpec(
        name="slope",
        label="Peak Exercise ST Slope (slope)",
        kind="categorical",
        help_text="Slope of the peak exercise ST segment (1–3).",
        options=[
            (1.0, "1 — Upsloping"),
            (2.0, "2 — Flat"),
            (3.0, "3 — Downsloping"),
        ],
    ),
    FeatureSpec(
        name="ca",
        label="Major Vessels Colored by Fluoroscopy (ca)",
        kind="categorical",
        help_text="Number of major vessels (0–3) colored by fluoroscopy. Dataset had 4 missing values.",
        options=[
            (0.0, "0 vessels"),
            (1.0, "1 vessel"),
            (2.0, "2 vessels"),
            (3.0, "3 vessels"),
        ],
    ),
    FeatureSpec(
        name="thal",
        label="Thalassemia Test Result (thal)",
        kind="categorical",
        help_text="Cleveland thal code (3, 6, or 7). Dataset had 2 missing values.",
        options=[
            (3.0, "3 — Normal"),
            (6.0, "6 — Fixed defect"),
            (7.0, "7 — Reversible defect"),
        ],
    ),
]


# ---------------------------------------------------------------------------
# 2. Diabetes (Pima Indians) — exact order of 8 features
# ---------------------------------------------------------------------------

DIABETES_FEATURE_SPECS: List[FeatureSpec] = [
    FeatureSpec(
        name="Pregnancies",
        label="Number of Pregnancies",
        kind="int",
        unit="count",
        help_text="Total number of times pregnant (0 is a valid value). Training range: 0–17.",
        min_value=0.0,
        max_value=30.0,
        train_min=0.0,
        train_max=17.0,
        step=1.0,
        fmt="%d",
        placeholder="e.g., 2",
    ),
    FeatureSpec(
        name="Glucose",
        label="Plasma Glucose Concentration",
        kind="float",
        unit="mg/dL",
        help_text="2-hour plasma glucose from OGTT. Training non-zero range: 44–199 mg/dL. Note: 0 is treated as missing.",
        min_value=0.0,
        max_value=600.0,
        train_min=44.0,
        train_max=199.0,
        step=1.0,
        fmt="%.1f",
        placeholder="e.g., 110",
        zero_is_missing=True,
    ),
    FeatureSpec(
        name="BloodPressure",
        label="Diastolic Blood Pressure",
        kind="float",
        unit="mm Hg",
        help_text="Diastolic blood pressure. Training non-zero range: 24–122 mm Hg. Note: 0 is treated as missing.",
        min_value=0.0,
        max_value=250.0,
        train_min=24.0,
        train_max=122.0,
        step=1.0,
        fmt="%.1f",
        placeholder="e.g., 72",
        zero_is_missing=True,
    ),
    FeatureSpec(
        name="SkinThickness",
        label="Triceps Skin Fold Thickness",
        kind="float",
        unit="mm",
        help_text="Triceps skin fold thickness. Training non-zero range: 7–99 mm. Note: 0 is treated as missing.",
        min_value=0.0,
        max_value=150.0,
        train_min=7.0,
        train_max=99.0,
        step=1.0,
        fmt="%.1f",
        placeholder="e.g., 29",
        zero_is_missing=True,
    ),
    FeatureSpec(
        name="Insulin",
        label="2-Hour Serum Insulin",
        kind="float",
        unit="µU/mL",
        help_text="2-hour serum insulin. Training non-zero range: 14–846 µU/mL. Note: 0 is treated as missing.",
        min_value=0.0,
        max_value=1500.0,
        train_min=14.0,
        train_max=846.0,
        step=1.0,
        fmt="%.1f",
        placeholder="e.g., 120",
        zero_is_missing=True,
    ),
    FeatureSpec(
        name="BMI",
        label="Body Mass Index (BMI)",
        kind="float",
        unit="kg/m²",
        help_text="Weight in kg divided by height in m². Training non-zero range: 18.2–67.1. Note: 0 is treated as missing.",
        min_value=0.0,
        max_value=100.0,
        train_min=18.2,
        train_max=67.1,
        step=0.1,
        fmt="%.1f",
        placeholder="e.g., 28.5",
        zero_is_missing=True,
    ),
    FeatureSpec(
        name="DiabetesPedigreeFunction",
        label="Diabetes Pedigree Function",
        kind="float",
        unit="score",
        help_text="Score estimating genetic diabetes likelihood from family history. Training range: 0.078–2.420.",
        min_value=0.0,
        max_value=5.0,
        train_min=0.078,
        train_max=2.42,
        step=0.001,
        fmt="%.3f",
        placeholder="e.g., 0.350",
    ),
    FeatureSpec(
        name="Age",
        label="Age",
        kind="int",
        unit="years",
        help_text="Shared from Patient Information. Training range: 21–81 years.",
        min_value=1.0,
        max_value=120.0,
        train_min=21.0,
        train_max=81.0,
        step=1.0,
        fmt="%d",
        shared_from="age",
    ),
]


# ---------------------------------------------------------------------------
# 3. Breast Cancer (WDBC) — exact order of 30 features
# ---------------------------------------------------------------------------

_BC_BASE_MEASUREMENTS: List[Tuple[str, str, str]] = [
    ("radius", "Radius", "Distance from center to points on perimeter (units)"),
    ("texture", "Texture", "Standard deviation of gray-scale values"),
    ("perimeter", "Perimeter", "Perimeter of the cell nucleus (units)"),
    ("area", "Area", "Area of the cell nucleus (sq. units)"),
    ("smoothness", "Smoothness", "Local variation in radius lengths"),
    ("compactness", "Compactness", "(perimeter² / area) − 1.0"),
    ("concavity", "Concavity", "Severity of concave portions of the contour"),
    ("concave_points", "Concave Points", "Number of concave portions of the contour"),
    ("symmetry", "Symmetry", "Nuclear symmetry measurement"),
    ("fractal_dimension", "Fractal Dimension", "Coastline approximation − 1"),
]

# Training min/max bounds from datasets/breast_cancer/wdbc.data
_BC_RANGES: Dict[str, Tuple[float, float]] = {
    "radius_mean": (6.981, 28.11),
    "texture_mean": (9.71, 39.28),
    "perimeter_mean": (43.79, 188.5),
    "area_mean": (143.5, 2501.0),
    "smoothness_mean": (0.05263, 0.1634),
    "compactness_mean": (0.01938, 0.3454),
    "concavity_mean": (0.0, 0.4268),
    "concave_points_mean": (0.0, 0.2012),
    "symmetry_mean": (0.106, 0.304),
    "fractal_dimension_mean": (0.04996, 0.09744),
    "radius_se": (0.1115, 2.873),
    "texture_se": (0.3602, 4.885),
    "perimeter_se": (0.757, 21.98),
    "area_se": (6.802, 542.2),
    "smoothness_se": (0.001713, 0.03113),
    "compactness_se": (0.002252, 0.1354),
    "concavity_se": (0.0, 0.396),
    "concave_points_se": (0.0, 0.05279),
    "symmetry_se": (0.007882, 0.07895),
    "fractal_dimension_se": (0.000895, 0.02984),
    "radius_worst": (7.93, 36.04),
    "texture_worst": (12.02, 49.54),
    "perimeter_worst": (50.41, 251.2),
    "area_worst": (185.2, 4254.0),
    "smoothness_worst": (0.07117, 0.2226),
    "compactness_worst": (0.02729, 1.058),
    "concavity_worst": (0.0, 1.252),
    "concave_points_worst": (0.0, 0.291),
    "symmetry_worst": (0.1565, 0.6638),
    "fractal_dimension_worst": (0.05504, 0.2075),
}


def _build_breast_cancer_specs() -> List[FeatureSpec]:
    specs: List[FeatureSpec] = []
    suffixes = [
        ("mean", "Mean", "Mean across nuclei"),
        ("se", "Standard Error", "Standard error across nuclei"),
        ("worst", "Worst", "Largest (mean of 3 largest values)"),
    ]
    high_precision_bases = {
        "smoothness",
        "compactness",
        "concavity",
        "concave_points",
        "symmetry",
        "fractal_dimension",
    }

    for suffix, group_label, group_desc in suffixes:
        for base_key, base_label, base_desc in _BC_BASE_MEASUREMENTS:
            col_name = f"{base_key}_{suffix}"
            train_min, train_max = _BC_RANGES[col_name]
            is_small = base_key in high_precision_bases or (suffix == "se" and base_key in {"radius", "texture", "perimeter"})
            fmt = "%.6f" if is_small else "%.2f"
            step = 0.0001 if base_key in high_precision_bases else 0.01
            mid_val = (train_min + train_max) / 2.0
            example_str = f"e.g., {mid_val:.4f}" if base_key in high_precision_bases else (f"e.g., {mid_val:.2f}" if suffix == "se" else f"e.g., {mid_val:.1f}")
            specs.append(
                FeatureSpec(
                    name=col_name,
                    label=f"{base_label} ({group_label})",
                    kind="float",
                    help_text=f"{base_desc} — {group_desc}. Training range: {train_min}–{train_max}.",
                    min_value=0.0,
                    max_value=None,
                    train_min=train_min,
                    train_max=train_max,
                    step=step,
                    fmt=fmt,
                    placeholder=example_str,
                    group=group_label,
                )
            )
    return specs


BREAST_CANCER_FEATURE_SPECS: List[FeatureSpec] = _build_breast_cancer_specs()


# ---------------------------------------------------------------------------
# Convenience lookups
# ---------------------------------------------------------------------------

FEATURE_SPECS_BY_DISEASE: Dict[str, List[FeatureSpec]] = {
    "heart_disease": HEART_FEATURE_SPECS,
    "diabetes": DIABETES_FEATURE_SPECS,
    "breast_cancer": BREAST_CANCER_FEATURE_SPECS,
}

EXPECTED_FEATURE_NAMES: Dict[str, List[str]] = {
    disease_key: [spec.name for spec in specs]
    for disease_key, specs in FEATURE_SPECS_BY_DISEASE.items()
}

SEX_OPTIONS: List[str] = ["Female", "Male", "Prefer not to say / Other"]
SEX_LABEL_TO_CODE: Dict[str, float] = {"Female": 0.0, "Male": 1.0}
