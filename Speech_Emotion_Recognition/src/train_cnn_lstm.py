
from pathlib import Path
import numpy as np
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report

from model_cnn_lstm import build_emotion_cnn_lstm


# Project paths
ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "dataset" / "processed" / "ravdess_mfcc_normalized.npz"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


# Load dataset
data = np.load(DATA_PATH)

X = data["X"].astype(np.float32)
y = data["y"].astype(np.int32)

train_idx = data["train_idx"]
val_idx = data["val_idx"]
test_idx = data["test_idx"]

class_names = data["class_names"].tolist()

X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]
X_test, y_test = X[test_idx], y[test_idx]

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Testing shape:", X_test.shape)


# Class weights
classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(zip(classes.tolist(), weights.tolist()))

print("\nClass weights:", class_weights)


# Build model
model = build_emotion_cnn_lstm(
    input_shape=X_train.shape[1:],
    num_classes=len(class_names)
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# Callbacks
checkpoint_path = MODEL_DIR / "best_emotion_cnn_lstm.keras"

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=0.00001,
        verbose=1
    )
]


# Train
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=60,
    batch_size=32,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)


# Save training history
history_path = RESULTS_DIR / "cnn_lstm_training_history.csv"

import pandas as pd

pd.DataFrame(history.history).to_csv(history_path, index=False)


# Load best model
best_model = tf.keras.models.load_model(checkpoint_path)


# Evaluate on test set
test_loss, test_accuracy = best_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\nFINAL TEST RESULTS")
print("------------------------------")
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")


# Classification report
predictions = best_model.predict(X_test, verbose=0)
predicted_labels = np.argmax(predictions, axis=1)

print("\nCLASSIFICATION REPORT")
print("------------------------------")

print(
    classification_report(
        y_test,
        predicted_labels,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0
    )
)

print("\nCNN-LSTM TRAINING COMPLETE")
