# Disease Prediction System (HealthPulse ML)

A unified multi-disease machine learning analytics application built with **Python**, **scikit-learn**, **XGBoost**, **Altair**, and **Streamlit**. The system loads three pre-trained disease prediction pipelines to assess structured clinical inputs for **Heart Disease**, **Diabetes**, and **Breast Cancer** within a modern healthcare analytics interface.

> **Medical Disclaimer:** This project is strictly an **educational and academic ML research demonstration**. Model probability outputs are **uncalibrated statistical estimates** derived from public benchmark datasets. They are **not** clinically validated disease risk percentages, **not** medical diagnoses, and must **not** be used for medication, screening, or treatment decisions.

---

## Project Objective & Problem Statement

Early screening across multiple chronic and oncological conditions often involves separate, inconsistent tools. This project explores a **unified, modular prediction interface** while strictly respecting the statistical boundaries of each clinical dataset:

- Keep each disease model independent with its own **exact feature schema, column order, data types, and preprocessing pipeline**.
- Never map unrelated clinical measurements across datasets.
- Never fabricate missing patient values or replace clinical inputs with hidden defaults.
- Surface classification decisions, probability splits, decision thresholds, and model limitations transparently through interactive visualizations.

---

## Datasets & Sources

All datasets live in `datasets/` and remain completely unmodified:

| Disease | File | Records | Model Features | Target Mapping | Notes |
|---|---|---:|---:|---|---|
| **Heart Disease** | `datasets/heart/processed.cleveland.data` | 303 | 13 | `num > 0` → `1` (disease), `0` → `0` | UCI Cleveland Heart Disease dataset. `ca` (4) and `thal` (2) contain missing values (`?`). |
| **Diabetes** | `datasets/diabetes/diabetes.csv` | 768 | 8 | `Outcome` (`1` positive, `0` negative) | Pima Indians Diabetes dataset. Zero values in `Glucose` (5), `BloodPressure` (35), `SkinThickness` (227), `Insulin` (374), and `BMI` (11) represent invalid/missing measurements. |
| **Breast Cancer** | `datasets/breast_cancer/wdbc.data` | 569 | 30 | `M` → `1` (Malignant), `B` → `0` (Benign) | Wisconsin Diagnostic Breast Cancer (WDBC). 357 Benign, 212 Malignant; fine-needle aspirate nucleus measurements (10 mean, 10 SE, 10 worst). |

---

## Exploratory Data Analysis & Preprocessing

Implemented in `src/data_loader.py`, `src/eda.py`, and `src/preprocessing.py` (outputs stored in `results/eda/`):

- **Data Loading (`src/data_loader.py`):** Assigns explicit column schemas for headerless UCI files (`HEART_COLUMNS`, `BREAST_CANCER_COLUMNS`) and parses `?` as missing in Cleveland Heart Disease.
- **EDA (`src/eda.py`):** Generates per-dataset text reports, feature distribution histograms, correlation matrices, target distributions, and per-feature boxplots inside `results/eda/`.
- **Preprocessing (`src/preprocessing.py`):**
  - **Heart Disease:** 5 numerical features (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`) imputed with median + `StandardScaler`; 8 categorical features (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`) imputed with most-frequent + `OneHotEncoder(handle_unknown="ignore")`.
  - **Diabetes:** Converts invalid zeros (`0` → `NaN`) in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` (*before* the pipeline), then imputes all 8 numerical features with median + `StandardScaler`. `Pregnancies = 0` is kept as a valid count.
  - **Breast Cancer:** Drops `id` and `diagnosis`; imputes all 30 numerical features with median + `StandardScaler`.
- **Train/Test Split:** Stratified 80 / 20 split (`test_size=0.2`, `random_state=42`, `stratify=y`). All imputation and scaling are fit strictly inside each `Pipeline` to avoid data leakage.

---

## Algorithms Implemented & Model Selection

Implemented in `src/train_models.py` using 5-fold Stratified Cross-Validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), selecting the best baseline model per dataset by **mean CV F1 score**:

- **Logistic Regression** (`max_iter=2000`)
- **SVM** (`kernel="rbf"`, `probability=True`)
- **Random Forest** (`n_estimators=300`)
- **XGBoost** (`n_estimators=200`, `max_depth=3`, `learning_rate=0.05`, `subsample=0.9`, `colsample_bytree=0.9`)

### Cross-Validation Results (Training Set Only — 5-Fold Stratified CV)

*Source: `results/model_evaluation/cross_validation_results.csv` (clearly separated from hold-out test metrics below).*

| Dataset | Model | CV Accuracy | CV Precision | CV Recall | CV F1 | CV ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Heart Disease | **Logistic Regression (selected)** | 0.8471 | 0.8768 | 0.7834 | **0.8245** | 0.9025 |
| Heart Disease | SVM | 0.8139 | 0.8303 | 0.7648 | 0.7893 | 0.8884 |
| Heart Disease | Random Forest | 0.8139 | 0.7967 | 0.8008 | 0.7958 | 0.8936 |
| Heart Disease | XGBoost | 0.8016 | 0.7848 | 0.7834 | 0.7825 | 0.8664 |
| Diabetes | **Logistic Regression (baseline)** | 0.7882 | 0.7638 | 0.5748 | **0.6545** | 0.8434 |
| Diabetes | SVM | 0.7801 | 0.7415 | 0.5842 | 0.6485 | 0.8333 |
| Diabetes | Random Forest | 0.7687 | 0.6995 | 0.6028 | 0.6458 | 0.8209 |
| Diabetes | XGBoost | 0.7508 | 0.6679 | 0.5843 | 0.6205 | 0.8214 |
| Breast Cancer | **Logistic Regression (selected)** | 0.9736 | 0.9771 | 0.9529 | **0.9640** | 0.9958 |
| Breast Cancer | SVM | 0.9714 | 0.9769 | 0.9471 | 0.9610 | 0.9949 |
| Breast Cancer | Random Forest | 0.9604 | 0.9584 | 0.9353 | 0.9461 | 0.9880 |
| Breast Cancer | XGBoost | 0.9692 | 0.9647 | 0.9529 | 0.9586 | 0.9938 |

---

## Diabetes Recall Improvement Experiment

The initial Diabetes baseline (`models/diabetes_model.joblib`, Logistic Regression @ `0.50`) achieved only `0.5000` recall on the hold-out test set. `src/improve_diabetes.py` evaluated class-weighted models across thresholds `[0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]` using **training-only out-of-fold probabilities** (`cross_val_predict`), selecting the highest validation F1 configuration with validation recall ≥ `0.65`:

- **Selected model:** `SVM Balanced` (`SVC(kernel="rbf", class_weight="balanced", probability=True)`)
- **Selected threshold:** **`0.30`** (stored alongside the fitted pipeline in `models/diabetes_improved_model.joblib` as a dictionary: `{"pipeline", "threshold", "model_name"}`)
- **Validation metrics** (`results/diabetes_improvement/selected_configuration.csv`): Recall `0.8224`, Precision `0.6090`, F1 `0.6998`, Accuracy `0.7541`, ROC-AUC `0.8353`.

### Diabetes Hold-Out Test Comparison: Baseline vs. Improved

*Source: `results/diabetes_improvement/test_model_comparison.csv` (the baseline file `models/diabetes_model.joblib` is preserved untouched and is **not** used in the web application).*

| Model | Threshold | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Original Logistic Regression *(baseline, untouched)* | 0.50 | 0.7078 | 0.6000 | 0.5000 | 0.5455 | 0.8130 |
| **Improved Balanced SVM *(used in app)*** | **0.30** | **0.7338** | 0.5844 | **0.8333** | **0.6870** | **0.8139** |

---

## Final Hold-Out Test Evaluation (Selected Application Models)

*Source: `results/visualizations/final_performance_comparison.csv` and `results/model_evaluation/final_test_results.csv`.*

| Disease | Saved Model File | Algorithm | Threshold | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Heart Disease** | `models/heart_disease_model.joblib` | Logistic Regression | 0.50 | 0.8852 | 0.8387 | 0.9286 | 0.8814 | 0.9665 |
| **Diabetes** | `models/diabetes_improved_model.joblib` | SVM Balanced (`SVC`) | **0.30** | 0.7338 | 0.5844 | 0.8333 | 0.6870 | 0.8139 |
| **Breast Cancer** | `models/breast_cancer_model.joblib` | Logistic Regression | 0.50 | 0.9649 | 0.9750 | 0.9286 | 0.9512 | 0.9960 |

---

## Application Features & Dashboard

The Streamlit web application (**HealthPulse ML**) combines all three saved models into a light, teal-accented healthcare analytics workspace:

1. **Home:** Welcoming patient-oriented bento layout featuring a hero greeting (`"Your Health, One Clearer Picture."`), **Patient Profile** card, **Clinical Forms** card with live status badges, decorative **Visual Analytics** card, prominent **Open Assessment** CTA, and three compact disease-category cards. Model/benchmark details stay hidden behind the Results page's expandable **Technical Details & Model Information** panel.
2. **Patient Info:** Clean session profile (`Reference ID`, `Age`, optional `Biological Sex`) showing plainly where each detail is used.
3. **Assessment:** Three separated clinical tabs (**Heart Disease**, **Diabetes**, **Breast Cancer** grouped into Mean / SE / Worst), zero fabricated defaults, optional blank-field estimation checkboxes (unchecked by default), live **Altair assessment-progress chart**, and a single unified **Submit Assessment** button.
4. **Results:**
   - Top bento summary showing dynamically computed **Highest** and **Lowest** numerical estimates (with explicit non-comparability disclaimer) plus assessment status.
   - Prominent **Side-by-Side Comparison Chart** with per-model threshold ticks (`50%` / `30%`) and rank badges.
   - **Three individual result cards**, each featuring an interactive **donut probability gauge**, **threshold bullet gauge**, Positive/Negative percentages, predicted classification, and concise plain-language summary.
   - Secondary visual row (**Positive vs. Negative Split** and **Distance from Threshold**).
   - Concise summary table, action buttons, and expandable **Technical Details & Model Information** (model names, saved thresholds, hold-out test benchmark chart, detailed interpretations, and exact ordered DataFrame audit) plus **Medical & Technical Safeguards**.

Navigation is provided by both a compact floating top pill bar (**Home**, **Patient Info**, **Assessment**, **Results**) and a **hidden hover-reveal overlay left drawer** (also accessible via keyboard focus and a compact menu button for touch devices).

---

## Application Architecture

- `app.py` — Streamlit entry point, sidebar + floating horizontal top pill navigation, model caching, page routing.
- `app_components/theme.py` — Global CSS design system (`Plus Jakarta Sans`, rounded floating cards, ambient teal canvas, featured gradient cards, inline SVG icon set, compact badges).
- `app_components/config.py` — Paths, selected model registry, exact ordered feature specs, categorical option mappings, validation bounds, and `DIABETES_INVALID_ZERO_COLUMNS`.
- `app_components/model_loader.py` — Loads only the 3 selected models, unpacks the improved Diabetes dictionary artifact, validates `feature_names_in_`, and extracts Heart Disease encoder categories.
- `app_components/preprocessing_bridge.py` — Replicates Diabetes `0 -> NaN` handling outside the fitted pipeline, validates bounds/types, merges only genuinely shared demographics (`age`, `sex`), and provides a read-only schema check against `src/preprocessing.py`.
- `app_components/inference.py` — Runs each model independently via `predict_proba()`, validates binary probabilities in `[0, 1]`, applies per-model thresholds, builds explanations, and computes dynamic highest/lowest estimates.
- `app_components/charts.py` — 7 interactive Altair chart builders styled in a unified teal / turquoise / muted-blue palette.
- `app_components/state.py` — Initializes all session state inputs to `None` / empty and handles reset/navigation.
- `app_components/home_view.py`, `patient_info_view.py`, `assessment_view.py`, `results_view.py` — Modular views for each page.
- `tests/test_prediction_engine.py` — Controlled unit & Streamlit `AppTest` suite verifying model selection, schema parity, `0.30` Diabetes threshold boundary, zero-to-`NaN` handling, validation rejection, error handling, tie handling, and chart rendering.

---

## Installation & Running Instructions

Use the existing project virtual environment on Windows PowerShell:

```powershell
# Launch the Streamlit web application
.\venv\Scripts\streamlit.exe run app.py

# Run the automated prediction & UI test suite
.\venv\Scripts\python.exe -m unittest tests/test_prediction_engine.py -v

# Run the existing standalone model verification script (optional)
.\venv\Scripts\python.exe src\verify_models.py
```

If setting up from scratch in a new environment, install `streamlit`, `altair`, `scikit-learn`, `xgboost`, `pandas`, `numpy`, `joblib`, `matplotlib`, and `seaborn` in a Python 3.13 virtual environment.

---

## Project Folder Structure

```text
Disease_Prediction/
├── .streamlit/
│   └── config.toml                # Light teal Streamlit base theme
├── app.py                         # Streamlit application entry point
├── app_components/                # Modular UI, theme, loader, inference & Altair charts
│   ├── __init__.py
│   ├── assessment_view.py
│   ├── charts.py
│   ├── config.py
│   ├── home_view.py
│   ├── inference.py
│   ├── model_loader.py
│   ├── patient_info_view.py
│   ├── preprocessing_bridge.py
│   ├── results_view.py
│   ├── state.py
│   └── theme.py
├── datasets/                      # Untouched benchmark datasets
│   ├── breast_cancer/wdbc.data
│   ├── diabetes/diabetes.csv
│   └── heart/processed.cleveland.data
├── models/                        # Untouched trained pipelines
│   ├── breast_cancer_model.joblib
│   ├── diabetes_improved_model.joblib
│   ├── diabetes_model.joblib      # Baseline (preserved, not used in app)
│   └── heart_disease_model.joblib
├── results/                       # Untouched EDA, CV, improvement & visualization reports
│   ├── diabetes_improvement/
│   ├── eda/
│   ├── model_evaluation/
│   └── visualizations/
├── src/                           # Untouched ML pipeline scripts
│   ├── data_loader.py
│   ├── eda.py
│   ├── evaluate_diabetes_improved.py
│   ├── improve_diabetes.py
│   ├── preprocessing.py
│   ├── train_models.py
│   ├── verify_models.py
│   └── visualize_results.py
├── tests/
│   └── test_prediction_engine.py  # Controlled unit & AppTest suite
└── README.md
```

---

## Limitations & Medical Disclaimer

- **Small, historical benchmark datasets:** The Cleveland Heart Disease (303 rows), Pima Indians Diabetes (768 rows), and WDBC (569 rows) datasets are small and do not represent general modern clinical populations.
- **Cross-dataset non-comparability:** Probabilities come from three independent, uncalibrated models trained on different populations and target definitions. The **highest numerical percentage** must **not** be interpreted as a patient's greatest actual medical risk.
- **Dataset-specific constraints:** The Pima Indians Diabetes dataset consists historically of female patients, and WDBC requires specialized fine-needle aspirate image-analysis measurements rather than routine clinic vitals.
- **Not a medical device:** This system is strictly for educational, research, and portfolio demonstration. Always consult a qualified healthcare professional for diagnosis or treatment.
