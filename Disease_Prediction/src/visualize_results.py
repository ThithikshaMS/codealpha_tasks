
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

from preprocessing import (
    prepare_heart_data,
    prepare_diabetes_data,
    prepare_breast_cancer_data,
    split_dataset
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results" / "visualizations"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# --------------------------------------------------
# 2. LOAD DATASETS
# --------------------------------------------------

datasets = {
    "Heart Disease": prepare_heart_data(),
    "Diabetes": prepare_diabetes_data(),
    "Breast Cancer": prepare_breast_cancer_data()
}


# --------------------------------------------------
# 3. LOAD SELECTED MODELS
# --------------------------------------------------

models = {
    "Heart Disease": joblib.load(
        MODEL_DIR / "heart_disease_model.joblib"
    ),

    "Diabetes": joblib.load(
        MODEL_DIR / "diabetes_improved_model.joblib"
    ),

    "Breast Cancer": joblib.load(
        MODEL_DIR / "breast_cancer_model.joblib"
    )
}

# Extract improved diabetes model and threshold
diabetes_artifact = models["Diabetes"]

diabetes_threshold = diabetes_artifact["threshold"]
models["Diabetes"] = diabetes_artifact["pipeline"]


# --------------------------------------------------
# 4. EVALUATE MODELS
# --------------------------------------------------

evaluation_results = []

roc_data = {}

for name, (X, y, _) in datasets.items():

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    model = models[name]

    probabilities = model.predict_proba(X_test)[:, 1]

    # Use 0.30 threshold for diabetes
    threshold = (
        diabetes_threshold if name == "Diabetes" else 0.50
    )

    predictions = (probabilities >= threshold).astype(int)

    # Confusion matrix
    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"]
    )

    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / f"{name.lower().replace(' ', '_')}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    roc_auc = auc(fpr, tpr)

    roc_data[name] = (fpr, tpr, roc_auc)

    # Save evaluation metrics
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score
    )

    evaluation_results.append({
        "Disease": name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1 Score": f1_score(y_test, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    })


# --------------------------------------------------
# 5. COMBINED ROC CURVE
# --------------------------------------------------

plt.figure(figsize=(9, 7))

for name, (fpr, tpr, roc_auc) in roc_data.items():

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{name} (AUC = {roc_auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random Classifier"
)

plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "combined_roc_curve.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 6. PERFORMANCE COMPARISON CHART
# --------------------------------------------------

results_df = pd.DataFrame(evaluation_results)

results_df.to_csv(
    RESULT_DIR / "final_performance_comparison.csv",
    index=False
)

metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]

results_melted = results_df.melt(
    id_vars="Disease",
    value_vars=metrics,
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(12, 7))

sns.barplot(
    data=results_melted,
    x="Disease",
    y="Score",
    hue="Metric"
)

plt.title("Disease Prediction Model Performance Comparison")
plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "performance_comparison.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 7. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 60)
print("FINAL MODEL PERFORMANCE")
print("=" * 60)

print(results_df.round(4).to_string(index=False))

print("\nVisualisations saved successfully!")
print("Location:", RESULT_DIR)
