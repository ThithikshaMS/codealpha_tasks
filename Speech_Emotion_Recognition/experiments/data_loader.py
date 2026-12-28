"""Safe data loader enforcing separation between dev (Actors 1-20) and locked test (Actors 21-24)."""

from __future__ import annotations

from typing import Dict

import numpy as np

from experiments.config import DEFAULT_CONFIG, ExperimentConfig, get_paths


VALID_FEATURE_SETS = ("log_mel_64", "mfcc20_delta")


def load_dev_data(feature_set: str, cfg: ExperimentConfig = DEFAULT_CONFIG) -> Dict[str, np.ndarray]:
    """Load development dataset (train Actors 1-16 + val Actors 17-20 ONLY)."""
    if feature_set not in VALID_FEATURE_SETS:
        raise ValueError(f"Unknown feature_set '{feature_set}'. Choose from {VALID_FEATURE_SETS}.")

    data_path = get_paths(cfg)["data_dir"] / f"dev_{feature_set}.npz"
    if not data_path.is_file():
        raise FileNotFoundError(f"Dev dataset not found: {data_path}")

    with np.load(data_path, allow_pickle=False) as npz:
        data = {k: npz[k] for k in npz.files}

    # Extra guard: ensure no locked test actors are present
    actors = data["actors"]
    if np.any(np.isin(actors, cfg.test_actors)):
        raise RuntimeError("SECURITY CHECK FAILED: locked test actors detected in dev dataset!")

    return data


def load_norm_stats(feature_set: str, cfg: ExperimentConfig = DEFAULT_CONFIG) -> Dict[str, np.ndarray]:
    if feature_set not in VALID_FEATURE_SETS:
        raise ValueError(f"Unknown feature_set '{feature_set}'. Choose from {VALID_FEATURE_SETS}.")
    stats_path = get_paths(cfg)["data_dir"] / f"norm_stats_{feature_set}.npz"
    if not stats_path.is_file():
        raise FileNotFoundError(f"Norm stats not found: {stats_path}")
    with np.load(stats_path, allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


def load_locked_test_data(
    feature_set: str,
    unlock_for_final_eval: bool = False,
    cfg: ExperimentConfig = DEFAULT_CONFIG,
) -> Dict[str, np.ndarray]:
    """Load locked test set (Actors 21-24). Refuses access unless explicitly unlocked."""
    if not unlock_for_final_eval:
        raise RuntimeError(
            "Test set (Actors 21-24) is LOCKED during development. "
            "Pass unlock_for_final_eval=True ONLY for the final approved evaluation."
        )
    if feature_set not in VALID_FEATURE_SETS:
        raise ValueError(f"Unknown feature_set '{feature_set}'. Choose from {VALID_FEATURE_SETS}.")

    test_path = get_paths(cfg)["data_dir"] / f"test_locked_{feature_set}.npz"
    if not test_path.is_file():
        raise FileNotFoundError(f"Locked test dataset not found: {test_path}")

    with np.load(test_path, allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}
