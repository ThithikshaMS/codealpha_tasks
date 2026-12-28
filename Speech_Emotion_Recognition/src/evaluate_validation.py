
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "dataset" / "processed" / "ravdess_mfcc_normalized.npz"
MODEL_PATH = ROOT / "models" / "best_emotion_cnn_lstm.keras"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Load validation data
data = np.load(DATA_PATH)

X = data["X"].astype(np.float32)
y = data["y"].astype(np.int32)
val_idx = data["val_idx"]
class_names = data["class_names"].tolist()

X_val = X[val_idx]
y_val = y[val_idx]

# Load best CNN-LSTM model
model = tf.keras.models.load_model(MODEL_PATH)

# Predict validation emotions
probabilities = model.predict(X_val, verbose=0)
predictions = np.argmax(probabilities, axis=1)

# Classification report
print("\nVALIDATION CLASSIFICATION REPORT")
print("--------------------------------")
print(classification_report(
    y_val,
    predictions,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
))

# Predicted class distribution
print("\nPREDICTED EMOTION DISTRIBUTION")
print("--------------------------------")
for index, emotion in enumerate(class_names):
    count = np.sum(predictions == index)
    print(f"{emotion:12}: {count}")

# Confusion matrix
cm = confusion_matrix(
    y_val,
    predictions,
    labels=np.arange(len(class_names))
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Emotion")
plt.ylabel("Actual Emotion")
plt.title("CNN-LSTM Validation Confusion Matrix")
plt.tight_layout()

output_path = RESULTS_DIR / "cnn_lstm_validation_confusion_matrix.png"
plt.savefig(output_path, dpi=300)
plt.show()

print("\nConfusion matrix saved to:", output_path)
