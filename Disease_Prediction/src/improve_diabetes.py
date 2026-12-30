
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score,
    confusion_matrix
)

from xgboost import XGBClassifier

from preprocessing import (
    prepare_diabetes_data,
    split_dataset
)


# --------------------------------------------------
# 1. DIRECTORIES
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results" / "diabetes_improvement"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

X, y, preprocessor = prepare_diabetes_data()

X_train, X_test, y_train, y_test = split_dataset(X, y)

print("\nDIABETES IMPROVEMENT EXPERIMENT")
print("-" * 55)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# --------------------------------------------------
# 3. DEFINE CANDIDATE MODELS
# --------------------------------------------------

models = {

    "Logistic Regression Balanced": LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ),

    "Random Forest Balanced": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "SVM Balanced": SVC(
        kernel="rbf",
        class_weight="balanced",
        probability=True,
        random_state=42
    ),

    "XGBoost Balanced": XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        scale_pos_weight=400 / 214,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}


# --------------------------------------------------
# 4. GENERATE TRAINING-ONLY VALIDATION PROBABILITIES
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []
candidate_data = {}

thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

for model_name, classifier in models.items():

    print(f"\nEvaluating {model_name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    probabilities = cross_val_predict(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    candidate_data[model_name] = probabilities

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_train,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_train,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_train,
            predictions,
            zero_division=0
        )

        accuracy = accuracy_score(
            y_train,
            predictions
        )

        auc = roc_auc_score(
            y_train,
            probabilities
        )

        results.append({
            "Model": model_name,
            "Threshold": threshold,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "ROC-AUC": auc
        })

        print(
            f"Threshold {threshold:.2f} | "
            f"Recall: {recall:.3f} | "
            f"Precision: {precision:.3f} | "
            f"F1: {f1:.3f}"
        )


# --------------------------------------------------
# 5. SAVE EXPERIMENT RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_path = RESULT_DIR / "threshold_comparison.csv"

results_df.to_csv(results_path, index=False)

print("\nTOP 10 EXPERIMENT CONFIGURATIONS")
print(
    results_df.sort_values(
        by="F1",
        ascending=False
    ).head(10).to_string(index=False)
)


# --------------------------------------------------
# 6. SELECT A MODEL USING TRAINING DATA ONLY
# --------------------------------------------------

# Require at least 65% recall, then maximize F1.
eligible = results_df[
    results_df["Recall"] >= 0.65
]

if eligible.empty:
    # If no candidate reaches the recall target,
    # choose the highest-recall configuration.
    best_row = results_df.sort_values(
        by=["Recall", "F1"],
        ascending=False
    ).iloc[0]

else:
    best_row = eligible.sort_values(
        by="F1",
        ascending=False
    ).iloc[0]

best_name = best_row["Model"]
best_threshold = float(best_row["Threshold"])

print("\nSELECTED CONFIGURATION")
print("Model:", best_name)
print("Threshold:", best_threshold)
print("Validation recall:", round(best_row["Recall"], 4))
print("Validation precision:", round(best_row["Precision"], 4))
print("Validation F1:", round(best_row["F1"], 4))


# --------------------------------------------------
# 7. FIT SELECTED MODEL ON COMPLETE TRAINING DATA
# --------------------------------------------------

best_classifier = models[best_name]

best_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", best_classifier)
])

best_pipeline.fit(X_train, y_train)


# --------------------------------------------------
# 8. SAVE IMPROVED MODEL
# --------------------------------------------------

improved_model_path = (
    MODEL_DIR / "diabetes_improved_model.joblib"
)

joblib.dump(
    {
        "pipeline": best_pipeline,
        "threshold": best_threshold,
        "model_name": best_name
    },
    improved_model_path
)


# --------------------------------------------------
# 9. SAVE TRAINING-ONLY SELECTION SUMMARY
# --------------------------------------------------

summary = pd.DataFrame([{
    "Selected Model": best_name,
    "Selected Threshold": best_threshold,
    "Validation Recall": best_row["Recall"],
    "Validation Precision": best_row["Precision"],
    "Validation F1": best_row["F1"],
    "Validation Accuracy": best_row["Accuracy"],
    "Validation ROC-AUC": best_row["ROC-AUC"]
}])

summary.to_csv(
    RESULT_DIR / "selected_configuration.csv",
    index=False
)


print("\n" + "=" * 55)
print("DIABETES IMPROVEMENT EXPERIMENT COMPLETED")
print("=" * 55)

print("Improved model saved at:", improved_model_path)
print("Experiment results saved at:", RESULT_DIR)

print("\nNOTE:")
print("The original test set was not used for model selection.")
print("The improved model has not yet been evaluated on the test set.")
