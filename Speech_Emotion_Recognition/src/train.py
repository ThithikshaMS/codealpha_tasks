
import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, accuracy_score

from model import build_emotion_cnn


# --------------------------------
# 1. Reproducibility
# --------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# --------------------------------
# 2. Load the prepared dataset
# --------------------------------

DATA_PATH = "dataset/processed/ravdess_mfcc_normalized.npz"

data = np.load(DATA_PATH)

X = data["X"]
y = data["y"]
class_names = data["class_names"].tolist()

train_idx = data["train_idx"]
val_idx = data["val_idx"]
test_idx = data["test_idx"]

print("Dataset loaded successfully.")
print("Feature shape:", X.shape)
print("Number of emotion classes:", len(class_names))


# --------------------------------
# 3. Create training,
#    validation and test sets
# --------------------------------

X_train = X[train_idx]
y_train = y[train_idx]

X_val = X[val_idx]
y_val = y[val_idx]

X_test = X[test_idx]
y_test = y[test_idx]

print("\nDataset split:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# --------------------------------
# 4. Calculate class weights
# --------------------------------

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

print("\nClass weights:")
for class_id, weight in class_weights.items():
    print(f"{class_names[class_id]}: {weight:.3f}")


# --------------------------------
# 5. Build and compile the CNN
# --------------------------------

model = build_emotion_cnn(
    input_shape=X_train.shape[1:],
    num_classes=len(class_names)
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# --------------------------------
# 6. Prepare saving folders
# --------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


# --------------------------------
# 7. Training callbacks
# --------------------------------

callbacks = [

    # Save the best model based on validation loss
    tf.keras.callbacks.ModelCheckpoint(
        filepath="models/best_emotion_cnn.keras",
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    ),

    # Stop when validation performance stops improving
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=12,
        restore_best_weights=True,
        verbose=1
    ),

    # Reduce learning rate when progress slows
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=0.000001,
        verbose=1
    )
]


# --------------------------------
# 8. Train the CNN
# --------------------------------

print("\nStarting CNN training...\n")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    class_weight=class_weights,
    callbacks=callbacks,
    shuffle=True,
    verbose=1
)


# --------------------------------
# 9. Save training history
# --------------------------------

history_df = pd.DataFrame(history.history)

history_df.to_csv(
    "results/training_history.csv",
    index=False
)

print("\nTraining history saved.")


# --------------------------------
# 10. Evaluate on unseen test data
# --------------------------------

print("\nEvaluating the best model on test data...\n")

best_model = tf.keras.models.load_model(
    "models/best_emotion_cnn.keras"
)

test_loss, test_accuracy = best_model.evaluate(
    X_test,
    y_test,
    verbose=1
)

predictions = best_model.predict(X_test, verbose=1)
predicted_classes = np.argmax(predictions, axis=1)

print("\nFINAL TEST RESULTS")
print("---------------------------")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Accuracy (%): {test_accuracy * 100:.2f}%")

print("\nCLASSIFICATION REPORT")
print("---------------------------")

print(
    classification_report(
        y_test,
        predicted_classes,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0
    )
)

print("\nOverall accuracy:", accuracy_score(y_test, predicted_classes))

print("\nTraining completed.")
