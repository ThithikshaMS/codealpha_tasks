
import pandas as pd
from pathlib import Path


# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "datasets"


# Column names for the Cleveland Heart Disease dataset
HEART_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]


# Column names for the Wisconsin Diagnostic Breast Cancer dataset
BREAST_CANCER_COLUMNS = [
    "id", "diagnosis",
    "radius_mean", "texture_mean", "perimeter_mean",
    "area_mean", "smoothness_mean", "compactness_mean",
    "concavity_mean", "concave_points_mean",
    "symmetry_mean", "fractal_dimension_mean",
    "radius_se", "texture_se", "perimeter_se",
    "area_se", "smoothness_se", "compactness_se",
    "concavity_se", "concave_points_se",
    "symmetry_se", "fractal_dimension_se",
    "radius_worst", "texture_worst", "perimeter_worst",
    "area_worst", "smoothness_worst", "compactness_worst",
    "concavity_worst", "concave_points_worst",
    "symmetry_worst", "fractal_dimension_worst"
]


def load_heart_dataset():
    path = DATASET_DIR / "heart" / "processed.cleveland.data"

    df = pd.read_csv(
        path,
        header=None,
        names=HEART_COLUMNS,
        na_values="?"
    )

    return df


def load_diabetes_dataset():
    path = DATASET_DIR / "diabetes" / "diabetes.csv"

    df = pd.read_csv(path)

    return df


def load_breast_cancer_dataset():
    path = DATASET_DIR / "breast_cancer" / "wdbc.data"

    df = pd.read_csv(
        path,
        header=None,
        names=BREAST_CANCER_COLUMNS
    )

    return df


def inspect_dataset(name, df):

    print("\n" + "=" * 65)
    print(f"DATASET: {name}")
    print("=" * 65)

    print("\nDataset dimensions:")
    print(df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nFirst five records:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate records:")
    print(df.duplicated().sum())

    print("\nStatistical summary:")
    print(df.describe(include="all"))

    print("\n" + "=" * 65)


if __name__ == "__main__":

    heart = load_heart_dataset()
    diabetes = load_diabetes_dataset()
    breast_cancer = load_breast_cancer_dataset()

    inspect_dataset("Heart Disease", heart)
    inspect_dataset("Diabetes", diabetes)
    inspect_dataset("Breast Cancer", breast_cancer)

    print("\nAll three datasets loaded successfully!")
