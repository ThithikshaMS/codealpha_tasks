"""Automated verification of inference/predict.py using DEV Actors 01-20 ONLY.

NEVER touches locked test Actors 21-24.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.config import DEFAULT_CONFIG, EMOTION_LABELS, get_paths
from experiments.data_loader import load_dev_data
from experiments.train_stage2 import compute_valid_frame_mfcc_stats
from inference.predict import (
    DEFAULT_MODEL_PATH,
    InvalidAudioError,
    ModelArtifactError,
    load_artifacts,
    predict_emotion,
    predict_emotion_from_bytes,
)


def run_tests() -> None:
    paths = get_paths(DEFAULT_CONFIG)
    raw_dir = paths["raw_dataset_dir"]

    print("=== 1. Artifact Loading & Config Hash ===")
    artifacts = load_artifacts(use_cache=False)
    print(f"Loaded: {artifacts.model_name} | feature_set={artifacts.feature_set} | hash={artifacts.config_hash}")
    assert artifacts.model_path == DEFAULT_MODEL_PATH.resolve()

    print("\n=== 2. Missing Model File Error Handling ===")
    try:
        load_artifacts(model_path=paths["project_root"] / "models" / "does_not_exist.joblib", use_cache=False)
        raise AssertionError("Expected ModelArtifactError for missing model")
    except ModelArtifactError as exc:
        print(f"PASS (ModelArtifactError): {exc}")

    print("\n=== 3. Exact Parity Check Against Stage 2 Dev NPZ (Actors 01-20) ===")
    dev = load_dev_data("mfcc20_delta")
    assert np.all(dev["actors"] <= 20), "LOCKED TEST ACTOR DETECTED IN DEV CHECK!"

    # Pick 1 validation clip (Actors 17-20) per emotion
    val_idx = dev["val_idx"]
    sample_indices = []
    for emo_id in range(len(EMOTION_LABELS)):
        candidates = [int(i) for i in val_idx if int(dev["y"][i]) == emo_id]
        sample_indices.append(candidates[0])

    max_prob_diff = 0.0
    for idx in sample_indices:
        fname = str(dev["filenames"][idx])
        actor_id = int(dev["actors"][idx])
        assert 1 <= actor_id <= 20, f"Forbidden actor {actor_id}"
        wav_path = raw_dir / f"Actor_{actor_id:02d}" / fname

        # Offline Stage 2 prediction from stored dev NPZ
        x_npz = dev["X"][idx : idx + 1]
        fl_npz = dev["frame_lengths"][idx : idx + 1]
        stats_npz = compute_valid_frame_mfcc_stats(x_npz, fl_npz)
        probs_npz = artifacts.pipeline.predict_proba(stats_npz)[0]

        # Live inference from raw WAV bytes
        wav_bytes = wav_path.read_bytes()
        res = predict_emotion_from_bytes(wav_bytes, return_waveform=True)
        probs_live = np.array([res["probabilities"][e] for e in EMOTION_LABELS], dtype=np.float64)

        diff = float(np.max(np.abs(probs_live - probs_npz)))
        max_prob_diff = max(max_prob_diff, diff)
        assert len(res["probabilities"]) == 8
        assert abs(sum(res["probabilities"].values()) - 1.0) < 1e-6
        assert all(0.0 <= v <= 1.0 for v in res["probabilities"].values())
        assert np.argmax(probs_live) == np.argmax(probs_npz), f"Prediction mismatch on {fname}"
        true_emo = EMOTION_LABELS[int(dev["y"][idx])]
        print(
            f"  {fname} | true={true_emo:9s} | pred={res['predicted_emotion']:9s} "
            f"({res['confidence']*100:5.1f}%) | max_diff={diff:.2e}"
        )

    assert max_prob_diff < 1e-4, f"Parity drift too large: {max_prob_diff}"
    print(f"PASS: Exact parity verified across all 8 emotions (max prob diff = {max_prob_diff:.2e})")

    print("\n=== 4. Invalid Audio Error Handling ===")
    # 4a. Empty bytes
    try:
        predict_emotion_from_bytes(b"")
        raise AssertionError("Expected InvalidAudioError for empty bytes")
    except InvalidAudioError as exc:
        print(f"PASS (empty): {exc}")

    # 4b. Corrupt non-WAV bytes
    try:
        predict_emotion_from_bytes(b"not a real wav file 1234567890")
        raise AssertionError("Expected InvalidAudioError for corrupt bytes")
    except InvalidAudioError as exc:
        print(f"PASS (corrupt): {exc}")

    # 4c. Too short (0.05 s)
    buf_short = io.BytesIO()
    sf.write(buf_short, np.sin(2 * np.pi * 440 * np.arange(800) / 16000).astype(np.float32), 16000, format="WAV")
    try:
        predict_emotion_from_bytes(buf_short.getvalue())
        raise AssertionError("Expected InvalidAudioError for short audio")
    except InvalidAudioError as exc:
        print(f"PASS (too short): {exc}")

    # 4d. Pure silence (1.5 s)
    buf_sil = io.BytesIO()
    sf.write(buf_sil, np.zeros(24000, dtype=np.float32), 16000, format="WAV")
    try:
        predict_emotion_from_bytes(buf_sil.getvalue())
        raise AssertionError("Expected InvalidAudioError for silence")
    except InvalidAudioError as exc:
        print(f"PASS (silence): {exc}")

    # 4e. Missing file path
    try:
        predict_emotion(Path("nonexistent_audio_file.wav"))
        raise AssertionError("Expected InvalidAudioError for missing path")
    except InvalidAudioError as exc:
        print(f"PASS (missing file): {exc}")

    print("\nALL INFERENCE TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
