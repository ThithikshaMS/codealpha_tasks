
from pathlib import Path
import numpy as np


def normalize_dataset():

    project_root = Path(__file__).resolve().parent.parent
    processed_dir = project_root / "dataset" / "processed"

    dataset_file = processed_dir / "ravdess_mfcc_dataset.npz"
    split_file = processed_dir / "dataset_splits.npz"

    if not dataset_file.is_file():
        raise FileNotFoundError("Processed dataset not found.")

    if not split_file.is_file():
        raise FileNotFoundError("Dataset split file not found.")

    # Load dataset
    with np.load(dataset_file, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        y = data["y"]
        actors = data["actors"]
        filenames = data["filenames"]
        frame_lengths = data["frame_lengths"]
        class_names = data["class_names"]

    # Load previously created split indices
    with np.load(split_file, allow_pickle=False) as splits:
        train_idx = splits["train_idx"]
        val_idx = splits["val_idx"]
        test_idx = splits["test_idx"]

    # Validate dimensions and lengths
    if len(X) != len(frame_lengths):
        raise ValueError("Feature and frame-length counts differ.")

    if not np.all((frame_lengths > 0) & (frame_lengths <= X.shape[2])):
        raise ValueError("Invalid frame lengths detected.")

    # Collect only real MFCC frames from training recordings
    training_frames = np.concatenate(
        [
            X[i, :, :frame_lengths[i], 0]
            for i in train_idx
        ],
        axis=1
    )

    # Calculate statistics separately for each MFCC coefficient
    feature_mean = np.mean(training_frames, axis=1)
    feature_std = np.std(training_frames, axis=1)

    # Avoid division by zero for constant features
    feature_std = np.where(
        feature_std < 1e-8,
        1.0,
        feature_std
    )

    # Create normalized feature array
    # Padding positions remain zero
    X_normalized = np.zeros_like(X, dtype=np.float32)

    for i in range(len(X)):

        valid_frames = frame_lengths[i]

        original_features = X[i, :, :valid_frames, 0]

        normalized_features = (
            original_features - feature_mean[:, np.newaxis]
        ) / feature_std[:, np.newaxis]

        X_normalized[i, :, :valid_frames, 0] = normalized_features

    # Save normalized dataset and training statistics
    output_file = processed_dir / "ravdess_mfcc_normalized.npz"

    np.savez_compressed(
        output_file,
        X=X_normalized,
        y=y,
        actors=actors,
        filenames=filenames,
        frame_lengths=frame_lengths,
        class_names=class_names,
        feature_mean=feature_mean,
        feature_std=feature_std,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx
    )

    print("NORMALIZATION COMPLETE")
    print("--------------------------")
    print("Normalized feature shape:", X_normalized.shape)
    print("Training frames used:", training_frames.shape[1])
    print("Mean shape:", feature_mean.shape)
    print("Standard deviation shape:", feature_std.shape)

    print(
        "Training feature mean:",
        round(float(training_frames.mean()), 4)
    )

    print(
        "Training feature standard deviation:",
        round(float(training_frames.std()), 4)
    )

    print("Padded frames remain zero.")
    print("Normalization statistics calculated from training data only.")
    print("\nSaved normalized dataset to:", output_file)


if __name__ == "__main__":
    normalize_dataset()
