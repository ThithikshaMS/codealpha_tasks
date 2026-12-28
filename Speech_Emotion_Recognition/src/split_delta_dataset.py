
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT / "dataset" / "processed"
    / "ravdess_mfcc_delta_dataset.npz"
)

OUTPUT_PATH = (
    ROOT / "dataset" / "processed"
    / "delta_dataset_splits.npz"
)


def split_dataset():

    data = np.load(DATA_PATH)

    X = data["X"]
    y = data["y"]
    actors = data["actors"]

    train_idx = np.where((actors >= 1) & (actors <= 16))[0]
    val_idx = np.where((actors >= 17) & (actors <= 20))[0]
    test_idx = np.where((actors >= 21) & (actors <= 24))[0]

    # Verify that every recording belongs to exactly one split
    all_indices = np.concatenate([
        train_idx, val_idx, test_idx
    ])

    assert len(all_indices) == len(X)
    assert len(np.unique(all_indices)) == len(X)

    # Verify that speakers do not overlap
    train_actors = set(actors[train_idx])
    val_actors = set(actors[val_idx])
    test_actors = set(actors[test_idx])

    assert train_actors.isdisjoint(val_actors)
    assert train_actors.isdisjoint(test_actors)
    assert val_actors.isdisjoint(test_actors)

    np.savez_compressed(
        OUTPUT_PATH,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx
    )

    print("\nDELTA DATASET SPLIT COMPLETE")
    print("----------------------------")
    print("Training recordings:", len(train_idx))
    print("Validation recordings:", len(val_idx))
    print("Testing recordings:", len(test_idx))
    print("Training actors:", sorted(train_actors))
    print("Validation actors:", sorted(val_actors))
    print("Testing actors:", sorted(test_actors))
    print("No actor overlap: True")
    print("\nSaved to:", OUTPUT_PATH)


if __name__ == "__main__":
    split_dataset()
