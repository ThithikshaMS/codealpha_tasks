
from pathlib import Path
from collections import Counter

import numpy as np

from audio_processing import load_audio, extract_mfcc_delta_features


EMOTION_LABELS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}


def prepare_dataset():

    project_root = Path(__file__).resolve().parent.parent
    dataset_dir = project_root / "dataset"

    audio_files = sorted(dataset_dir.glob("Actor_*/*.wav"))

    if not audio_files:
        raise FileNotFoundError("No RAVDESS WAV files found.")

    print(f"Found {len(audio_files)} audio files.")

    features = []
    frame_lengths = []
    labels = []
    actor_ids = []
    filenames = []

    for index, file_path in enumerate(audio_files, start=1):

        parts = file_path.stem.split("-")

        if len(parts) != 7:
            print(f"Skipping invalid filename: {file_path.name}")
            continue

        emotion_code = parts[2]
        actor_id = int(parts[6])

        if emotion_code not in EMOTION_LABELS:
            print(f"Skipping unknown emotion: {file_path.name}")
            continue

        audio, sample_rate = load_audio(file_path)

        # Extract MFCC, delta and delta-delta features
        extracted_features = extract_mfcc_delta_features(
            audio,
            sample_rate,
            n_mfcc=40
        )

        features.append(extracted_features)
        frame_lengths.append(extracted_features.shape[1])
        labels.append(int(emotion_code) - 1)
        actor_ids.append(actor_id)
        filenames.append(file_path.name)

        if index % 100 == 0:
            print(f"Processed {index}/{len(audio_files)} files.")

    if not features:
        raise ValueError("No valid audio features were extracted.")

    max_frames = max(feature.shape[1] for feature in features)

    padded_features = []

    for feature in features:

        padding = max_frames - feature.shape[1]

        padded_feature = np.pad(
            feature,
            ((0, 0), (0, padding), (0, 0)),
            mode="constant"
        )

        padded_features.append(padded_feature)

    X = np.stack(padded_features).astype(np.float32)

    y = np.array(labels, dtype=np.int64)
    actors = np.array(actor_ids, dtype=np.int64)

    output_dir = dataset_dir / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save as a separate experiment; preserve original dataset
    output_file = output_dir / "ravdess_mfcc_delta_dataset.npz"

    np.savez_compressed(
        output_file,
        X=X,
        y=y,
        actors=actors,
        filenames=np.array(filenames),
        class_names=np.array(list(EMOTION_LABELS.values())),
        sample_rate=22050,
        n_mfcc=40,
        max_frames=max_frames,
        frame_lengths=np.array(frame_lengths, dtype=np.int32),
        feature_channels=np.array([
            "mfcc",
            "delta",
            "delta_delta"
        ])
    )

    print("\nDELTA FEATURE DATASET PREPARATION COMPLETE")
    print("------------------------------------------")
    print("Total recordings:", len(X))
    print("Feature shape:", X.shape)
    print("Label shape:", y.shape)
    print("Unique actors:", len(np.unique(actors)))
    print("Maximum time frames:", max_frames)

    print("\nEmotion distribution:")

    emotion_counts = Counter(labels)

    for code, emotion in EMOTION_LABELS.items():
        print(f"{emotion}: {emotion_counts[int(code) - 1]}")

    print("\nSaved dataset to:", output_file)


if __name__ == "__main__":
    prepare_dataset()
