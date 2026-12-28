"""Automated integrity checks for built Stage 1 datasets (labels, splits, shapes, finiteness, padding, norm)."""

from __future__ import annotations

import numpy as np

from experiments.config import DEFAULT_CONFIG, EMOTION_LABELS, ExperimentConfig, get_paths
from experiments.data_loader import VALID_FEATURE_SETS
from experiments.utils import parse_ravdess_filename, save_json


def _verify_split_integrity(data: dict, expected_actors: tuple[int, ...], label: str) -> dict:
    X = data["X"]
    mask = data["mask"]
    fl = data["frame_lengths"]
    y = data["y"]
    actors = data["actors"]
    filenames = data["filenames"]
    n = len(X)

    assert X.ndim == 4, f"{label}: expected 4D features, got {X.ndim}D"
    assert X.dtype == np.float32, f"{label}: expected float32 features, got {X.dtype}"
    assert mask.shape == (n, X.shape[2]), f"{label}: mask shape mismatch {mask.shape}"
    assert mask.dtype == np.bool_, f"{label}: expected bool mask, got {mask.dtype}"
    assert len(fl) == len(y) == len(actors) == len(filenames) == n, f"{label}: array length mismatch"

    assert np.all(np.isfinite(X)), f"{label}: non-finite values found in X"
    assert np.all((fl > 0) & (fl <= X.shape[2])), f"{label}: invalid frame_lengths"

    # Mask alignment + padding zero check + non-zero valid content check
    max_pad_abs = 0.0
    for i in range(n):
        valid = int(fl[i])
        assert np.all(mask[i, :valid]), f"{label}: mask False in valid region at idx {i}"
        assert not np.any(mask[i, valid:]), f"{label}: mask True in padded region at idx {i}"
        if valid < X.shape[2]:
            pad_abs = float(np.max(np.abs(X[i, :, valid:, :])))
            if pad_abs > max_pad_abs:
                max_pad_abs = pad_abs
        assert float(np.max(np.abs(X[i, :, :valid, :]))) > 0.0, f"{label}: all-zero valid clip at idx {i}"

    assert max_pad_abs == 0.0, f"{label}: non-zero padding detected ({max_pad_abs})"

    # Filename-to-label/actor exact match
    for i, fname in enumerate(filenames):
        meta = parse_ravdess_filename(data_path_placeholder := __import__("pathlib").Path(str(fname)))
        assert int(y[i]) == meta["emotion_id"], f"{label}: label mismatch for {fname}"
        assert int(actors[i]) == meta["actor_id"], f"{label}: actor mismatch for {fname}"

    actual_actors = sorted(set(actors.tolist()))
    assert set(actual_actors) == set(expected_actors), f"{label}: actor mismatch {actual_actors} vs {sorted(expected_actors)}"

    male = sum(1 for a in actual_actors if a % 2 == 1)
    female = sum(1 for a in actual_actors if a % 2 == 0)
    class_counts = {EMOTION_LABELS[c]: int(np.sum(y == c)) for c in range(len(EMOTION_LABELS))}

    return {
        "n_samples": int(n),
        "shape": list(X.shape),
        "actors": actual_actors,
        "gender_counts": {"M": male, "F": female},
        "class_counts": class_counts,
        "max_abs_padding": max_pad_abs,
        "frame_len_min": int(fl.min()),
        "frame_len_max": int(fl.max()),
        "truncated_count": int(data["truncated"].sum()),
        "fallback_count": int(data["fallback_used"].sum()),
    }


def validate_all(cfg: ExperimentConfig = DEFAULT_CONFIG) -> dict:
    paths = get_paths(cfg)
    data_dir = paths["data_dir"]
    reports_dir = paths["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    report = {"config_hash": cfg.config_hash(), "feature_sets": {}, "all_passed": False}

    for fs in VALID_FEATURE_SETS:
        dev_path = data_dir / f"dev_{fs}.npz"
        test_path = data_dir / f"test_locked_{fs}.npz"
        stats_path = data_dir / f"norm_stats_{fs}.npz"

        with np.load(dev_path, allow_pickle=False) as d:
            dev = {k: d[k] for k in d.files}
        with np.load(test_path, allow_pickle=False) as t:
            test = {k: t[k] for k in t.files}
        with np.load(stats_path, allow_pickle=False) as s:
            stats = {k: s[k] for k in s.files}

        # Strict split checks
        train_idx = dev["train_idx"]
        val_idx = dev["val_idx"]
        assert len(train_idx) + len(val_idx) == len(dev["X"])
        assert len(np.intersect1d(train_idx, val_idx)) == 0
        assert set(dev["actors"][train_idx]).isdisjoint(set(dev["actors"][val_idx]))
        assert set(dev["actors"]).isdisjoint(set(test["actors"]))
        assert len(dev["X"]) + len(test["X"]) == 1440

        dev_check = _verify_split_integrity(dev, cfg.train_actors + cfg.val_actors, f"{fs}:dev")
        # Structural integrity ONLY on locked test (no predictive metrics or plots)
        test_check = _verify_split_integrity(test, cfg.test_actors, f"{fs}:test_locked")

        # Verify expected RAVDESS counts
        for name_c, expected_c in [("neutral", 64)] + [(e, 128) for e in EMOTION_LABELS[1:]]:
            assert int(np.sum(dev["y"][train_idx] == EMOTION_LABELS.index(name_c))) == expected_c
        for name_c, expected_c in [("neutral", 16)] + [(e, 32) for e in EMOTION_LABELS[1:]]:
            assert int(np.sum(dev["y"][val_idx] == EMOTION_LABELS.index(name_c))) == expected_c
            assert int(np.sum(test["y"] == EMOTION_LABELS.index(name_c))) == expected_c

        # Train-only normalization sanity check
        assert set(stats["fit_actor_ids"].tolist()) == set(cfg.train_actors)
        n_ch = dev["X"].shape[3]
        ch_stats = {}
        for ch in range(n_ch):
            vals = np.concatenate(
                [dev["X"][int(i), :, : int(dev["frame_lengths"][int(i)]), ch] for i in train_idx],
                axis=1,
            )
            m = float(vals.mean())
            sd = float(vals.std())
            ch_stats[str(dev["channel_names"][ch])] = {
                "train_mean": round(m, 5),
                "train_std": round(sd, 5),
                "train_min": round(float(vals.min()), 3),
                "train_max": round(float(vals.max()), 3),
            }
            if float(stats["clip_sigma"]) < 0:
                assert abs(m) < 1e-3, f"{fs} ch {ch}: unexpected train mean {m}"
                assert abs(sd - 1.0) < 1e-3, f"{fs} ch {ch}: unexpected train std {sd}"

        report["feature_sets"][fs] = {
            "dev": dev_check,
            "test_locked_integrity_only": test_check,
            "train_normalized_stats": ch_stats,
        }

    report["all_passed"] = True
    out = reports_dir / "validation_report.json"
    save_json(report, out)
    print(f"ALL VALIDATION CHECKS PASSED. Report saved to: {out}")
    return report


if __name__ == "__main__":
    validate_all()
