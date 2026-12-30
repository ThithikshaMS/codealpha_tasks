
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from data_loader import (
    load_heart_dataset,
    load_diabetes_dataset,
    load_breast_cancer_dataset
)


# --------------------------------------------------
# 1. HEART DISEASE DATASET
# --------------------------------------------------

def prepare_heart_data():

    df = load_heart_dataset()

    # Convert disease severity (0-4) into binary target
    y = (df["num"] > 0).astype(int)

    X = df.drop(columns=["num"])

    numerical_features = [
        "age", "trestbps", "chol", "thalach", "oldpeak"
    ]

    categorical_features = [
        "sex", "cp", "fbs", "restecg",
        "exang", "slope", "ca", "thal"
    ]

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return X, y, preprocessor


# --------------------------------------------------
# 2. DIABETES DATASET
# --------------------------------------------------

def prepare_diabetes_data():

    df = load_diabetes_dataset()

    X = df.drop(columns=["Outcome"]).copy()
    y = df["Outcome"]

    # Zero is not a valid measurement for these features.
    # Treat it as missing data.
    invalid_zero_columns = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    X[invalid_zero_columns] = X[invalid_zero_columns].replace(0, np.nan)

    numerical_features = X.columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features)
    ])

    return X, y, preprocessor


# --------------------------------------------------
# 3. BREAST CANCER DATASET
# --------------------------------------------------

def prepare_breast_cancer_data():

    df = load_breast_cancer_dataset()

    # B = Benign (0), M = Malignant (1)
    y = df["diagnosis"].map({
        "B": 0,
        "M": 1
    })

    # Remove ID and diagnosis from input features
    X = df.drop(columns=["id", "diagnosis"])

    numerical_features = X.columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features)
    ])

    return X, y, preprocessor


# --------------------------------------------------
# 4. TRAIN-TEST SPLIT
# --------------------------------------------------

def split_dataset(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# 5. CHECK ALL THREE DATASETS
# --------------------------------------------------

if __name__ == "__main__":

    datasets = {
        "Heart Disease": prepare_heart_data,
        "Diabetes": prepare_diabetes_data,
        "Breast Cancer": prepare_breast_cancer_data
    }

    print("\n" + "=" * 55)
    print("DATA PREPROCESSING")
    print("=" * 55)

    for name, prepare_function in datasets.items():

        print(f"\n{'-' * 55}")
        print(f"DATASET: {name}")
        print("-" * 55)

        X, y, preprocessor = prepare_function()

        X_train, X_test, y_train, y_test = split_dataset(X, y)

        print("Original feature shape:", X.shape)
        print("Training feature shape:", X_train.shape)
        print("Testing feature shape:", X_test.shape)

        print("\nTraining target distribution:")
        print(y_train.value_counts().sort_index())

        print("\nTesting target distribution:")
        print(y_test.value_counts().sort_index())

        print("\nPreprocessing configuration:")
        print(preprocessor)

    print("\n" + "=" * 55)
    print("ALL PREPROCESSING CHECKS COMPLETED SUCCESSFULLY!")
    print("=" * 55)
