
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)

from model_cnn_lstm_delta import build_cnn_lstm_model


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "dataset" / "processed" / "ravdess_mfcc_delta_normalized.npz"
SPLIT_PATH = PROJECT_ROOT / "dataset" / "processed" / "delta_dataset_splits.npz"

MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "best_emotion_cnn_lstm_delta.keras"
HISTORY_PATH = RESULTS_DIR / "cnn_lstm_delta_training_history.csv"


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading normalized delta dataset...")

dataset = np.load(DATA_PATH, allow_pickle=True)
splits = np.load(SPLIT_PATH, allow_pickle=True)

X = dataset["X"]
y = dataset["y"]

train_indices = splits["train_idx"]
val_indices = splits["val_idx"]

X_train = X[train_indices]
y_train = y[train_indices]

X_val = X[val_indices]
y_val = y[val_indices]

print("\nDATASET INFORMATION")
print("-------------------")
print("Training features:", X_train.shape)
print("Training labels:", y_train.shape)
print("Validation features:", X_val.shape)
print("Validation labels:", y_val.shape)


# --------------------------------------------------
# 3. CALCULATE CLASS WEIGHTS
# --------------------------------------------------

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(class_id): float(weight)
    for class_id, weight in zip(classes, weights)
}

print("\nCLASS WEIGHTS")
print("-------------")
print(class_weights)


# --------------------------------------------------
# 4. BUILD MODEL
# --------------------------------------------------

print("\nBuilding CNN-LSTM delta model...")

model = build_cnn_lstm_model(
    input_shape=(40, 228, 3),
    num_classes=8
)

model.compile(
    optimizer=Adam(learning_rate=0.0005),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# --------------------------------------------------
# 5. TRAINING CALLBACKS
# --------------------------------------------------

checkpoint = ModelCheckpoint(
    filepath=str(MODEL_PATH),
    monitor="val_loss",
    save_best_only=True,
    mode="min",
    verbose=1
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=4,
    min_lr=0.00001,
    verbose=1
)


# --------------------------------------------------
# 6. TRAIN MODEL
# --------------------------------------------------

print("\nStarting delta CNN-LSTM training...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=60,
    batch_size=32,
    class_weight=class_weights,
    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ],
    verbose=1
)


# --------------------------------------------------
# 7. SAVE TRAINING HISTORY
# --------------------------------------------------

history_df = pd.DataFrame(history.history)
history_df.to_csv(HISTORY_PATH, index=False)

print("\nTRAINING COMPLETED")
print("------------------")
print("Best model saved at:", MODEL_PATH)
print("Training history saved at:", HISTORY_PATH)

best_epoch = np.argmin(history.history["val_loss"]) + 1

print("Best validation-loss epoch:", best_epoch)
print(
    "Best validation accuracy:",
    round(max(history.history["val_accuracy"]) * 100, 2),
    "%"
)
