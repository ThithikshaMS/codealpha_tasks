
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from preprocessing import prepare_diabetes_data, split_dataset


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results" / "diabetes_improvement"

# Recreate the same split used during the original experiment
X, y, _ = prepare_diabetes_data()
X_train, X_test, y_train, y_test = split_dataset(X, y)

# Load original model
original_model = joblib.load(
    MODEL_DIR / "diabetes_model.joblib"
)

# Load improved model and its selected threshold
improved_artifact = joblib.load(
    MODEL_DIR / "diabetes_improved_model.joblib"
)

improved_model = improved_artifact["pipeline"]
threshold = improved_artifact["threshold"]

models = {
    "Original Logistic Regression": (
        original_model, 0.50
    ),
    "Improved SVM": (
        improved_model, threshold
    )
}

results = []

for name, (model, selected_threshold) in models.items():

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= selected_threshold
    ).astype(int)

    metrics = {
        "Model": name,
        "Threshold": selected_threshold,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    }

    results.append(metrics)

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULT_DIR / "test_model_comparison.csv",
    index=False
)

print("\nFINAL TEST COMPARISON")
print(results_df.to_string(index=False))

print("\nComparison saved in:", RESULT_DIR)
