
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT / "dataset" / "processed"
    / "ravdess_mfcc_delta_dataset.npz"
)

SPLIT_PATH = (
    ROOT / "dataset" / "processed"
    / "delta_dataset_splits.npz"
)

OUTPUT_PATH = (
    ROOT / "dataset" / "processed"
    / "ravdess_mfcc_delta_normalized.npz"
)


def normalize_dataset():

    data = np.load(DATA_PATH)
    splits = np.load(SPLIT_PATH)

    X = data["X"].astype(np.float32)
    y = data["y"]
    actors = data["actors"]
    filenames = data["filenames"]
    frame_lengths = data["frame_lengths"]
    class_names = data["class_names"]
    feature_channels = data["feature_channels"]

    train_idx = splits["train_idx"]
    val_idx = splits["val_idx"]
    test_idx = splits["test_idx"]

    num_coefficients = X.shape[1]
    num_channels = X.shape[3]

    feature_mean = np.zeros(
        (num_coefficients, num_channels),
        dtype=np.float32
    )

    feature_std = np.zeros(
        (num_coefficients, num_channels),
        dtype=np.float32
    )

    # Calculate statistics using training data only.
    for coefficient in range(num_coefficients):

        for channel in range(num_channels):

            values = []

            for index in train_idx:

                valid_frames = int(frame_lengths[index])

                values.append(
                    X[index, coefficient, :valid_frames, channel]
                )

            values = np.concatenate(values)

            feature_mean[coefficient, channel] = np.mean(values)
            feature_std[coefficient, channel] = np.std(values)

            if feature_std[coefficient, channel] < 1e-8:
                feature_std[coefficient, channel] = 1.0

    # Normalize real frames. Padding remains zero.
    X_normalized = np.zeros_like(X, dtype=np.float32)

    for index in range(len(X)):

        valid_frames = int(frame_lengths[index])

        for channel in range(num_channels):

            X_normalized[index, :, :valid_frames, channel] = (
                X[index, :, :valid_frames, channel]
                - feature_mean[:, channel, np.newaxis]
            ) / feature_std[:, channel, np.newaxis]

    assert np.all(np.isfinite(X_normalized))

    np.savez_compressed(
        OUTPUT_PATH,
        X=X_normalized,
        y=y,
        actors=actors,
        filenames=filenames,
        frame_lengths=frame_lengths,
        class_names=class_names,
        feature_channels=feature_channels,
        feature_mean=feature_mean,
        feature_std=feature_std,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx
    )

    # Verify normalized training statistics.
    print("\nDELTA DATASET NORMALIZATION COMPLETE")
    print("------------------------------------")
    print("Normalized feature shape:", X_normalized.shape)
    print("Mean shape:", feature_mean.shape)
    print("Standard deviation shape:", feature_std.shape)

    for channel, name in enumerate(feature_channels):
        training_values = []

        for index in train_idx:
            valid_frames = int(frame_lengths[index])

            training_values.append(
                X_normalized[
                    index, :, :valid_frames, channel
                ].reshape(-1)
            )

        training_values = np.concatenate(training_values)

        print(f"\n{name}:")
        print("Training mean:", round(float(np.mean(training_values)), 4))
        print("Training std:", round(float(np.std(training_values)), 4))

    print("\nAll values finite:", np.all(np.isfinite(X_normalized)))
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    normalize_dataset()
