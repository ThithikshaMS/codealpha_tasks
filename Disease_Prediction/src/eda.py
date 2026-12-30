
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from data_loader import (
    load_heart_dataset,
    load_diabetes_dataset,
    load_breast_cancer_dataset
)


# --------------------------------------------------
# PROJECT PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results" / "eda"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# --------------------------------------------------
# 1. TARGET DISTRIBUTION
# --------------------------------------------------

def plot_target_distribution(df, target, name):

    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x=target,
        hue=target,
        palette="Set2",
        legend=False
    )

    plt.title(f"{name} - Target Distribution")
    plt.xlabel("Target Class")
    plt.ylabel("Number of Records")

    plt.tight_layout()

    plt.savefig(RESULTS_DIR / f"{name}_target_distribution.png")
    plt.close()


# --------------------------------------------------
# 2. FEATURE DISTRIBUTIONS
# --------------------------------------------------

def plot_feature_distributions(df, name):

    numerical_df = df.select_dtypes(include="number")

    numerical_df = numerical_df.drop(
        columns=["id"],
        errors="ignore"
    )

    numerical_df.hist(
        figsize=(18, 14),
        bins=20,
        edgecolor="black"
    )

    plt.suptitle(
        f"{name} - Feature Distributions",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(RESULTS_DIR / f"{name}_feature_distributions.png")
    plt.close()


# --------------------------------------------------
# 3. CORRELATION HEATMAP
# --------------------------------------------------

def plot_correlation(df, name):

    numeric_df = df.select_dtypes(include="number")

    numeric_df = numeric_df.drop(
        columns=["id"],
        errors="ignore"
    )

    correlation = numeric_df.corr()

    plt.figure(figsize=(15, 11))

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        linewidths=0.3
    )

    plt.title(f"{name} - Correlation Heatmap")

    plt.tight_layout()

    plt.savefig(RESULTS_DIR / f"{name}_correlation.png")
    plt.close()


# --------------------------------------------------
# 4. BOXPLOTS
# --------------------------------------------------

def plot_boxplots(df, name):

    numeric_df = df.select_dtypes(include="number")

    numeric_df = numeric_df.drop(
        columns=["id"],
        errors="ignore"
    )

    for column in numeric_df.columns:

        plt.figure(figsize=(7, 4))

        sns.boxplot(
            x=numeric_df[column],
            color="skyblue"
        )

        plt.title(f"{name} - {column}")
        plt.tight_layout()

        plt.savefig(
            RESULTS_DIR / f"{name}_{column}_boxplot.png"
        )

        plt.close()


# --------------------------------------------------
# 5. ZERO VALUE ANALYSIS
# --------------------------------------------------

def inspect_zero_values(df, name):

    print(f"\n{name} - Zero Value Analysis")

    numeric_df = df.select_dtypes(include="number")

    for column in numeric_df.columns:

        count = (numeric_df[column] == 0).sum()

        if count > 0:

            print(f"{column}: {count} zero values")


# --------------------------------------------------
# 6. DATASET REPORT
# --------------------------------------------------

def save_dataset_report(df, name):

    report_path = RESULTS_DIR / f"{name}_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:

        file.write(f"DATASET REPORT: {name}\n")
        file.write("=" * 50 + "\n\n")

        file.write(f"Dimensions: {df.shape}\n\n")

        file.write("Column Information:\n")
        file.write(str(df.dtypes) + "\n\n")

        file.write("Missing Values:\n")
        file.write(str(df.isnull().sum()) + "\n\n")

        file.write("Duplicate Records:\n")
        file.write(str(df.duplicated().sum()) + "\n\n")

        file.write("Statistical Summary:\n")
        file.write(str(df.describe(include="all")) + "\n\n")


# --------------------------------------------------
# 7. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    heart = load_heart_dataset()
    diabetes = load_diabetes_dataset()
    breast = load_breast_cancer_dataset()

    # Heart disease: binary target for EDA
    heart["target"] = (heart["num"] > 0).astype(int)

    # Breast cancer: encode diagnosis for EDA
    breast["target"] = breast["diagnosis"].map({
        "B": 0,
        "M": 1
    })

    datasets = {
        "Heart_Disease": (heart, "target"),
        "Diabetes": (diabetes, "Outcome"),
        "Breast_Cancer": (breast, "target")
    }

    for name, (df, target) in datasets.items():

        print("\n" + "=" * 60)
        print(f"EXPLORATORY DATA ANALYSIS: {name}")
        print("=" * 60)

        plot_target_distribution(df, target, name)

        plot_feature_distributions(df, name)

        plot_correlation(df, name)

        plot_boxplots(df, name)

        inspect_zero_values(df, name)

        save_dataset_report(df, name)

        print(f"\nEDA completed for {name}")

    print("\n" + "=" * 60)
    print("ALL EDA TASKS COMPLETED SUCCESSFULLY!")
    print(f"Results saved in: {RESULTS_DIR}")
    print("=" * 60)
