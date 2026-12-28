"""Deterministic seeding, RAVDESS filename parsing, and safe I/O helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
from typing import Dict, List

import numpy as np

from experiments.config import EMOTION_CODE_TO_ID, EMOTION_LABELS


def set_global_seed(seed: int, configure_tf: bool = False) -> None:
    """Set deterministic seeds across Python, NumPy, and optionally TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if configure_tf:
        os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
        import tensorflow as tf

        tf.random.set_seed(seed)


def parse_ravdess_filename(file_path: Path) -> Dict[str, object]:
    """Parse metadata encoded in a RAVDESS speech WAV filename."""
    parts = file_path.stem.split("-")
    if len(parts) != 7:
        raise ValueError(f"Invalid RAVDESS filename format: {file_path.name}")

    modality, vocal_channel, emotion_code, intensity, statement, repetition, actor_str = parts
    if emotion_code not in EMOTION_CODE_TO_ID:
        raise ValueError(f"Unknown emotion code '{emotion_code}' in {file_path.name}")

    emotion_id = EMOTION_CODE_TO_ID[emotion_code]
    actor_id = int(actor_str)
    if not (1 <= actor_id <= 24):
        raise ValueError(f"Actor ID out of range (1..24) in {file_path.name}: {actor_id}")

    return {
        "path": file_path,
        "filename": file_path.name,
        "modality": modality,
        "vocal_channel": vocal_channel,
        "emotion_code": emotion_code,
        "emotion_id": emotion_id,
        "emotion_name": EMOTION_LABELS[emotion_id],
        "intensity": int(intensity),
        "statement": int(statement),
        "repetition": int(repetition),
        "actor_id": actor_id,
        "gender": "M" if actor_id % 2 == 1 else "F",
    }


def list_ravdess_files(raw_dataset_dir: Path, actors: tuple | None = None) -> List[Dict[str, object]]:
    """Return sorted parsed RAVDESS WAV records, optionally filtered by actor IDs."""
    wav_paths = sorted(raw_dataset_dir.glob("Actor_*/*.wav"))
    if not wav_paths:
        raise FileNotFoundError(f"No RAVDESS WAV files found under: {raw_dataset_dir}")

    actor_filter = set(actors) if actors is not None else None
    records: List[Dict[str, object]] = []
    for wav_path in wav_paths:
        rec = parse_ravdess_filename(wav_path)
        if actor_filter is None or rec["actor_id"] in actor_filter:
            records.append(rec)
    return records


def save_json(payload: dict, output_path: Path) -> None:
    """Write a JSON file with UTF-8 encoding, creating parent directories if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)
