
from pathlib import Path

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier

from preprocessing import (
    prepare_heart_data,
    prepare_diabetes_data,
    prepare_breast_cancer_data,
    split_dataset
)


# --------------------------------------------------
# 1. PROJECT DIRECTORIES
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results" / "model_evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. DEFINE MACHINE LEARNING MODELS
# --------------------------------------------------

def get_models():

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=42
        ),

        "SVM": SVC(
            kernel="rbf",
            probability=True,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )
    }


# --------------------------------------------------
# 3. TRAIN AND SELECT THE BEST MODEL
# --------------------------------------------------

def train_dataset(name, prepare_function):

    print("\n" + "=" * 65)
    print(f"TRAINING DATASET: {name}")
    print("=" * 65)

    X, y, preprocessor = prepare_function()

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    models = get_models()

    cross_validation = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    cv_results = []
    fitted_candidates = {}

    # ----------------------------------------------
    # Compare models using training data only
    # ----------------------------------------------

    for model_name, classifier in models.items():

        print(f"\nEvaluating: {model_name}")

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cross_validation,
            scoring=scoring,
            n_jobs=-1
        )

        mean_f1 = scores["test_f1"].mean()

        cv_results.append({
            "Dataset": name,
            "Model": model_name,
            "CV Accuracy": scores["test_accuracy"].mean(),
            "CV Precision": scores["test_precision"].mean(),
            "CV Recall": scores["test_recall"].mean(),
            "CV F1": mean_f1,
            "CV ROC-AUC": scores["test_roc_auc"].mean()
        })

        fitted_candidates[model_name] = pipeline

        print(f"Mean CV F1: {mean_f1:.4f}")
        print(
            f"Mean CV ROC-AUC: "
            f"{scores['test_roc_auc'].mean():.4f}"
        )

    # ----------------------------------------------
    # Select best model using CV F1
    # ----------------------------------------------

    best_result = max(cv_results, key=lambda x: x["CV F1"])

    best_model_name = best_result["Model"]
    best_model = fitted_candidates[best_model_name]

    print("\nSelected model:", best_model_name)

    # ----------------------------------------------
    # Fit selected model on complete training data
    # ----------------------------------------------

    best_model.fit(X_train, y_train)

    # ----------------------------------------------
    # Evaluate the selected model ONCE on test data
    # ----------------------------------------------

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    test_metrics = {
        "Dataset": name,
        "Best Model": best_model_name,
        "Test Accuracy": accuracy_score(y_test, y_pred),
        "Test Precision": precision_score(y_test, y_pred, zero_division=0),
        "Test Recall": recall_score(y_test, y_pred, zero_division=0),
        "Test F1": f1_score(y_test, y_pred, zero_division=0),
        "Test ROC-AUC": roc_auc_score(y_test, y_prob)
    }

    print("\nFINAL TEST RESULTS")
    print("-" * 45)

    for metric, value in test_metrics.items():

        if isinstance(value, float):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # ----------------------------------------------
    # Save selected model
    # ----------------------------------------------

    model_path = MODEL_DIR / f"{name.lower().replace(' ', '_')}_model.joblib"

    joblib.dump(best_model, model_path)

    print(f"\nSaved model: {model_path}")

    return cv_results, test_metrics


# --------------------------------------------------
# 4. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    datasets = {
        "Heart Disease": prepare_heart_data,
        "Diabetes": prepare_diabetes_data,
        "Breast Cancer": prepare_breast_cancer_data
    }

    all_cv_results = []
    all_test_results = []

    for name, prepare_function in datasets.items():

        cv_results, test_metrics = train_dataset(
            name,
            prepare_function
        )

        all_cv_results.extend(cv_results)
        all_test_results.append(test_metrics)

    # Save cross-validation comparison
    cv_df = pd.DataFrame(all_cv_results)

    cv_path = RESULT_DIR / "cross_validation_results.csv"
    cv_df.to_csv(cv_path, index=False)

    # Save final test results
    test_df = pd.DataFrame(all_test_results)

    test_path = RESULT_DIR / "final_test_results.csv"
    test_df.to_csv(test_path, index=False)

    print("\n" + "=" * 65)
    print("ALL MODEL TRAINING COMPLETED!")
    print("=" * 65)

    print("\nCross-validation comparison:")
    print(cv_df.to_string(index=False))

    print("\nFinal test results:")
    print(test_df.to_string(index=False))

    print("\nModels saved in:", MODEL_DIR)
    print("Results saved in:", RESULT_DIR)
