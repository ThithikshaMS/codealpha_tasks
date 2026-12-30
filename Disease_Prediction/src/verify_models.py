from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

model_files = {
    "Heart Disease": "heart_disease_model.joblib",
    "Original Diabetes": "diabetes_model.joblib",
    "Improved Diabetes": "diabetes_improved_model.joblib",
    "Breast Cancer": "breast_cancer_model.joblib"
}

print("=" * 55)
print("FINAL MODEL VERIFICATION")
print("=" * 55)

for name, filename in model_files.items():

    path = MODEL_DIR / filename

    print(f"\n{name}")
    print("-" * 40)

    if not path.exists():
        print("ERROR: Model file not found!")
        continue

    artifact = joblib.load(path)

    if name == "Improved Diabetes":
        model = artifact["pipeline"]
        print("Threshold:", artifact["threshold"])
        print("Selected algorithm:", artifact["model_name"])
    else:
        model = artifact

    print("File:", filename)
    print("Model class:", type(model.named_steps["classifier"]).__name__)
    print("Pipeline loaded successfully!")

print("\n" + "=" * 55)
print("VERIFICATION COMPLETED")
print("=" * 55)