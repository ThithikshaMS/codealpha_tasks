
from pathlib import Path
import numpy as np


def validate_and_split():

    project_root = Path(__file__).resolve().parent.parent

    dataset_file = (
        project_root
        / "dataset"
        / "processed"
        / "ravdess_mfcc_dataset.npz"
    )

    if not dataset_file.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found: {dataset_file}"
        )

    # Load saved dataset
    data = np.load(dataset_file, allow_pickle=False)

    X = data["X"]
    y = data["y"]
    actors = data["actors"]
    filenames = data["filenames"]

    print("DATASET VALIDATION")
    print("--------------------------")

    # Check dimensions
    assert X.ndim == 4, "Features must have 4 dimensions."
    assert X.shape[1] == 40, "Expected 40 MFCC coefficients."
    assert X.shape[-1] == 1, "Expected one channel."

    assert len(X) == len(y) == len(actors) == len(filenames), (
        "Dataset arrays have inconsistent lengths."
    )

    # Check numerical values
    assert np.all(np.isfinite(X)), "Features contain invalid values."

    # Check labels and actors
    assert set(np.unique(y)).issubset(set(range(8))), (
        "Unexpected emotion labels found."
    )

    assert set(np.unique(actors)).issubset(set(range(1, 25))), (
        "Unexpected actor IDs found."
    )

    # Verify labels and actor IDs against filenames
    for i, filename in enumerate(filenames):

        parts = str(filename).removesuffix(".wav").split("-")

        assert len(parts) == 7, f"Invalid filename: {filename}"

        expected_label = int(parts[2]) - 1
        expected_actor = int(parts[6])

        assert y[i] == expected_label, (
            f"Emotion label mismatch: {filename}"
        )

        assert actors[i] == expected_actor, (
            f"Actor ID mismatch: {filename}"
        )

    print("Feature shape:", X.shape)
    print("Label shape:", y.shape)
    print("Actor count:", len(np.unique(actors)))
    print("All feature values are finite.")
    print("All labels and actor IDs match filenames.")

    # Speaker-independent actor split
    train_actors = np.arange(1, 17)
    val_actors = np.arange(17, 21)
    test_actors = np.arange(21, 25)

    train_idx = np.where(np.isin(actors, train_actors))[0]
    val_idx = np.where(np.isin(actors, val_actors))[0]
    test_idx = np.where(np.isin(actors, test_actors))[0]

    # Verify that no actor occurs in multiple splits
    assert set(actors[train_idx]).isdisjoint(set(actors[val_idx]))
    assert set(actors[train_idx]).isdisjoint(set(actors[test_idx]))
    assert set(actors[val_idx]).isdisjoint(set(actors[test_idx]))

    # Verify every recording is assigned exactly once
    all_indices = np.concatenate([train_idx, val_idx, test_idx])

    assert len(all_indices) == len(X)
    assert len(np.unique(all_indices)) == len(X)

    # Save split indices for later training
    output_file = (
        project_root
        / "dataset"
        / "processed"
        / "dataset_splits.npz"
    )

    np.savez_compressed(
        output_file,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        train_actors=train_actors,
        val_actors=val_actors,
        test_actors=test_actors
    )

    print("\nDATASET SPLITTING COMPLETE")
    print("--------------------------")
    print("Training recordings:", len(train_idx))
    print("Validation recordings:", len(val_idx))
    print("Testing recordings:", len(test_idx))

    print("\nTraining actors:", train_actors)
    print("Validation actors:", val_actors)
    print("Testing actors:", test_actors)

    print("\nSaved split information to:", output_file)


if __name__ == "__main__":
    validate_and_split()
