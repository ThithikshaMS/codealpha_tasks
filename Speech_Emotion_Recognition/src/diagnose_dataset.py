
from pathlib import Path
import numpy as np

project_root = Path(__file__).resolve().parent.parent

data_path = (
    project_root
    / "dataset"
    / "processed"
    / "ravdess_mfcc_normalized.npz"
)

data = np.load(data_path)

X = data["X"]
y = data["y"]
actors = data["actors"]
frame_lengths = data["frame_lengths"]
class_names = data["class_names"].tolist()

train_idx = data["train_idx"]
val_idx = data["val_idx"]
test_idx = data["test_idx"]


# 1. Check emotion distribution in each split

print("\nEMOTION DISTRIBUTION")
print("=" * 45)

for split_name, indices in [
    ("Training", train_idx),
    ("Validation", val_idx),
    ("Testing", test_idx)
]:
    print(f"\n{split_name}:")

    for class_id, emotion in enumerate(class_names):
        count = np.sum(y[indices] == class_id)
        print(f"{emotion:12s}: {count}")


# 2. Check recording lengths

print("\n\nRECORDING LENGTH STATISTICS")
print("=" * 45)

for split_name, indices in [
    ("Training", train_idx),
    ("Validation", val_idx),
    ("Testing", test_idx)
]:
    lengths = frame_lengths[indices]

    print(f"\n{split_name}:")
    print("Minimum frames:", lengths.min())
    print("Maximum frames:", lengths.max())
    print("Average frames:", round(float(lengths.mean()), 2))
    print(
        "Average padding:",
        round(float((X.shape[2] - lengths).mean()), 2)
    )


# 3. Verify normalized training features

training_values = np.concatenate([
    X[i, :, :frame_lengths[i], 0]
    for i in train_idx
], axis=1)

print("\n\nNORMALIZATION CHECK")
print("=" * 45)

print("Training feature mean:",
      round(float(training_values.mean()), 5))

print("Training feature std:",
      round(float(training_values.std()), 5))

print("All values finite:", np.all(np.isfinite(X)))


# 4. Check actor distribution

print("\n\nACTOR DISTRIBUTION")
print("=" * 45)

for split_name, indices in [
    ("Training", train_idx),
    ("Validation", val_idx),
    ("Testing", test_idx)
]:
    print(f"\n{split_name}:")
    print("Actors:", np.unique(actors[indices]))
    print("Recordings:", len(indices))


print("\nDIAGNOSTICS COMPLETE")
