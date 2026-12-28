"""Reproducible dataset builder for Stage 1 (DO NOT RUN until trim_top_db & max_duration_sec are approved).

Builds TWO completely independent feature sets:
  1. log_mel_64    : (N, 64, max_frames, 1)
  2. mfcc20_delta  : (N, 20, max_frames, 3)

Writes physically separated files:
  - experiments/data/dev_<name>.npz          (Actors 1-20: train + val ONLY)
  - experiments/data/test_locked_<name>.npz  (Actors 21-24: LOCKED)
  - experiments/data/norm_stats_<name>.npz   (train-only mean/std + config snapshot)
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

import numpy as np

from experiments.audio_preprocess import (
    extract_log_mel,
    extract_mfcc_delta,
    extract_summary_metadata,
    load_audio,
    maybe_normalize_loudness,
    pad_or_crop_feature,
    trim_silence_guarded,
)
from experiments.config import DEFAULT_CONFIG, EMOTION_LABELS, ExperimentConfig, get_paths
from experiments.utils import list_ravdess_files, save_json, set_global_seed


def _fit_channel_norm_stats(
    X: np.ndarray,
    frame_lengths: np.ndarray,
    train_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-band, per-channel mean/std using valid (unpadded) training frames ONLY."""
    n_freq = X.shape[1]
    n_ch = X.shape[3]
    mean = np.zeros((n_freq, n_ch), dtype=np.float32)
    std = np.ones((n_freq, n_ch), dtype=np.float32)

    for ch in range(n_ch):
        chunks = [X[int(i), :, : int(frame_lengths[int(i)]), ch] for i in train_idx]
        stacked = np.concatenate(chunks, axis=1).astype(np.float64)
        ch_mean = np.mean(stacked, axis=1)
        ch_std = np.std(stacked, axis=1)
        ch_std = np.where(ch_std < 1e-8, 1.0, ch_std)
        mean[:, ch] = ch_mean.astype(np.float32)
        std[:, ch] = ch_std.astype(np.float32)

    return mean, std


def _apply_channel_norm(
    X: np.ndarray,
    frame_lengths: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    clip_sigma: float | None = None,
) -> np.ndarray:
    """Normalize valid frames only; padded regions remain strictly 0.0."""
    X_norm = np.zeros_like(X, dtype=np.float32)
    for i in range(len(X)):
        valid = int(frame_lengths[i])
        vals = (X[i, :, :valid, :] - mean[:, np.newaxis, :]) / std[:, np.newaxis, :]
        if clip_sigma is not None:
            vals = np.clip(vals, -clip_sigma, clip_sigma)
        X_norm[i, :, :valid, :] = vals.astype(np.float32)
    return X_norm


def _save_feature_set(
    name: str,
    X_raw: np.ndarray,
    masks: np.ndarray,
    frame_lengths: np.ndarray,
    truncated_flags: np.ndarray,
    y: np.ndarray,
    actors: np.ndarray,
    intensities: np.ndarray,
    statements: np.ndarray,
    filenames: np.ndarray,
    raw_rms: np.ndarray,
    trimmed_rms: np.ndarray,
    raw_durations: np.ndarray,
    trimmed_durations: np.ndarray,
    energy_loss_pct: np.ndarray,
    fallback_flags: np.ndarray,
    cfg: ExperimentConfig,
    channel_names: List[str],
    clip_sigma: float | None,
    data_dir,
) -> dict:
    train_mask_global = np.isin(actors, cfg.train_actors)
    val_mask_global = np.isin(actors, cfg.val_actors)
    test_mask_global = np.isin(actors, cfg.test_actors)

    train_idx_global = np.where(train_mask_global)[0]
    val_idx_global = np.where(val_mask_global)[0]
    test_idx_global = np.where(test_mask_global)[0]

    # Strict actor disjointness assertions
    assert set(actors[train_idx_global]).isdisjoint(set(actors[val_idx_global]))
    assert set(actors[train_idx_global]).isdisjoint(set(actors[test_idx_global]))
    assert set(actors[val_idx_global]).isdisjoint(set(actors[test_idx_global]))
    assert len(train_idx_global) + len(val_idx_global) + len(test_idx_global) == len(X_raw)

    # Fit normalization strictly on training valid frames
    mean, std = _fit_channel_norm_stats(X_raw, frame_lengths, train_idx_global)
    X_norm = _apply_channel_norm(X_raw, frame_lengths, mean, std, clip_sigma=clip_sigma)

    # Build physically separated dev (Actors 1-20) and locked test (Actors 21-24) arrays
    dev_idx_global = np.concatenate([train_idx_global, val_idx_global])
    dev_idx_global.sort()

    dev_actors = actors[dev_idx_global]
    dev_train_idx = np.where(np.isin(dev_actors, cfg.train_actors))[0].astype(np.int64)
    dev_val_idx = np.where(np.isin(dev_actors, cfg.val_actors))[0].astype(np.int64)

    common_meta = dict(
        class_names=np.array(EMOTION_LABELS),
        channel_names=np.array(channel_names),
        sample_rate=np.int64(cfg.sample_rate),
        hop_length=np.int64(cfg.hop_length),
        n_fft=np.int64(cfg.n_fft),
        config_hash=np.array(cfg.config_hash()),
    )

    dev_path = data_dir / f"dev_{name}.npz"
    np.savez_compressed(
        dev_path,
        X=X_norm[dev_idx_global],
        mask=masks[dev_idx_global],
        frame_lengths=frame_lengths[dev_idx_global],
        truncated=truncated_flags[dev_idx_global],
        y=y[dev_idx_global],
        actors=dev_actors,
        intensities=intensities[dev_idx_global],
        statements=statements[dev_idx_global],
        filenames=filenames[dev_idx_global],
        raw_rms=raw_rms[dev_idx_global],
        trimmed_rms=trimmed_rms[dev_idx_global],
        raw_durations=raw_durations[dev_idx_global],
        trimmed_durations=trimmed_durations[dev_idx_global],
        energy_loss_pct=energy_loss_pct[dev_idx_global],
        fallback_used=fallback_flags[dev_idx_global],
        train_idx=dev_train_idx,
        val_idx=dev_val_idx,
        **common_meta,
    )

    test_path = data_dir / f"test_locked_{name}.npz"
    np.savez_compressed(
        test_path,
        X=X_norm[test_idx_global],
        mask=masks[test_idx_global],
        frame_lengths=frame_lengths[test_idx_global],
        truncated=truncated_flags[test_idx_global],
        y=y[test_idx_global],
        actors=actors[test_idx_global],
        intensities=intensities[test_idx_global],
        statements=statements[test_idx_global],
        filenames=filenames[test_idx_global],
        raw_rms=raw_rms[test_idx_global],
        trimmed_rms=trimmed_rms[test_idx_global],
        raw_durations=raw_durations[test_idx_global],
        trimmed_durations=trimmed_durations[test_idx_global],
        energy_loss_pct=energy_loss_pct[test_idx_global],
        fallback_used=fallback_flags[test_idx_global],
        **common_meta,
    )

    stats_path = data_dir / f"norm_stats_{name}.npz"
    np.savez_compressed(
        stats_path,
        feature_mean=mean,
        feature_std=std,
        clip_sigma=np.float32(-1.0 if clip_sigma is None else clip_sigma),
        channel_names=np.array(channel_names),
        config_hash=np.array(cfg.config_hash()),
        fit_actor_ids=np.array(cfg.train_actors, dtype=np.int64),
    )

    return {
        "name": name,
        "shape_all": list(X_norm.shape),
        "dev_shape": list(X_norm[dev_idx_global].shape),
        "test_locked_shape": list(X_norm[test_idx_global].shape),
        "dev_path": str(dev_path),
        "test_locked_path": str(test_path),
        "norm_stats_path": str(stats_path),
        "truncated_train": int(truncated_flags[train_idx_global].sum()),
        "truncated_val": int(truncated_flags[val_idx_global].sum()),
        "truncated_test": int(truncated_flags[test_idx_global].sum()),
        "channel_names": channel_names,
    }


def build_datasets(cfg: ExperimentConfig = DEFAULT_CONFIG) -> dict:
    if cfg.max_duration_sec is None:
        raise ValueError(
            "cfg.max_duration_sec is not finalized yet! "
            "Run experiments.audit_silence_trim first, review the train-set p95/p99/max durations, "
            "and approve max_duration_sec before building datasets."
        )

    set_global_seed(cfg.seed)
    paths = get_paths(cfg)
    data_dir = paths["data_dir"]
    data_dir.mkdir(parents=True, exist_ok=True)
    max_frames = int(cfg.max_frames)

    records = list_ravdess_files(paths["raw_dataset_dir"])
    print(f"Building Stage 1 datasets from {len(records)} files (max_duration_sec={cfg.max_duration_sec}, max_frames={max_frames})...")

    mel_list, mel_masks, mel_lens, mel_trunc = [], [], [], []
    mfcc_list, mfcc_masks, mfcc_lens, mfcc_trunc = [], [], [], []
    y_list, actor_list, int_list, stmt_list, fname_list = [], [], [], [], []
    raw_rms_l, trim_rms_l, raw_dur_l, trim_dur_l, eloss_l, fb_l = [], [], [], [], [], []
    fallback_events: List[Dict[str, object]] = []
    truncation_events: List[Dict[str, object]] = []

    for rec in records:
        audio_raw, _ = load_audio(rec["path"], cfg)
        audio_trim, info = trim_silence_guarded(audio_raw, cfg, top_db=cfg.trim_top_db)
        audio_proc = maybe_normalize_loudness(audio_trim, cfg)
        summary = extract_summary_metadata(audio_raw, audio_trim, cfg)

        split_tag = (
            "train"
            if rec["actor_id"] in cfg.train_actors
            else ("val" if rec["actor_id"] in cfg.val_actors else "test_locked")
        )

        if info.fallback_used:
            fallback_events.append(
                {
                    "split": split_tag,
                    "filename": rec["filename"],
                    "actor_id": int(rec["actor_id"]),
                    "applied_top_db": info.applied_top_db,
                    "fallback_reason": info.fallback_reason,
                    "raw_duration_sec": round(info.raw_duration_sec, 3),
                    "final_duration_sec": round(info.final_duration_sec, 3),
                    "final_energy_loss_pct": round(info.final_energy_loss_pct, 4),
                }
            )

        # Independent feature extraction
        log_mel = extract_log_mel(audio_proc, cfg)
        mfcc_d = extract_mfcc_delta(audio_proc, cfg)

        p_mel, m_mel, l_mel, t_mel = pad_or_crop_feature(log_mel, max_frames, cfg.overflow_policy)
        p_mfcc, m_mfcc, l_mfcc, t_mfcc = pad_or_crop_feature(mfcc_d, max_frames, cfg.overflow_policy)

        if t_mel or t_mfcc:
            truncation_events.append(
                {
                    "split": split_tag,
                    "filename": rec["filename"],
                    "actor_id": int(rec["actor_id"]),
                    "raw_duration_sec": round(info.raw_duration_sec, 3),
                    "trimmed_duration_sec": round(info.final_duration_sec, 3),
                    "log_mel_frames_before": int(log_mel.shape[1]),
                    "mfcc_frames_before": int(mfcc_d.shape[1]),
                    "max_frames": int(max_frames),
                    "overflow_policy": cfg.overflow_policy,
                }
            )

        mel_list.append(p_mel)
        mel_masks.append(m_mel)
        mel_lens.append(l_mel)
        mel_trunc.append(t_mel)

        mfcc_list.append(p_mfcc)
        mfcc_masks.append(m_mfcc)
        mfcc_lens.append(l_mfcc)
        mfcc_trunc.append(t_mfcc)

        y_list.append(rec["emotion_id"])
        actor_list.append(rec["actor_id"])
        int_list.append(rec["intensity"])
        stmt_list.append(rec["statement"])
        fname_list.append(rec["filename"])
        raw_rms_l.append(summary["raw_rms"])
        trim_rms_l.append(summary["trimmed_rms"])
        raw_dur_l.append(info.raw_duration_sec)
        trim_dur_l.append(info.final_duration_sec)
        eloss_l.append(info.final_energy_loss_pct)
        fb_l.append(info.fallback_used)

    y = np.array(y_list, dtype=np.int64)
    actors = np.array(actor_list, dtype=np.int64)
    intensities = np.array(int_list, dtype=np.int64)
    statements = np.array(stmt_list, dtype=np.int64)
    filenames = np.array(fname_list)
    raw_rms = np.array(raw_rms_l, dtype=np.float32)
    trimmed_rms = np.array(trim_rms_l, dtype=np.float32)
    raw_durations = np.array(raw_dur_l, dtype=np.float32)
    trimmed_durations = np.array(trim_dur_l, dtype=np.float32)
    energy_loss_pct = np.array(eloss_l, dtype=np.float32)
    fallback_flags = np.array(fb_l, dtype=bool)

    mel_meta = _save_feature_set(
        name="log_mel_64",
        X_raw=np.stack(mel_list).astype(np.float32),
        masks=np.stack(mel_masks).astype(bool),
        frame_lengths=np.array(mel_lens, dtype=np.int32),
        truncated_flags=np.array(mel_trunc, dtype=bool),
        y=y,
        actors=actors,
        intensities=intensities,
        statements=statements,
        filenames=filenames,
        raw_rms=raw_rms,
        trimmed_rms=trimmed_rms,
        raw_durations=raw_durations,
        trimmed_durations=trimmed_durations,
        energy_loss_pct=energy_loss_pct,
        fallback_flags=fallback_flags,
        cfg=cfg,
        channel_names=["log_mel_db"],
        clip_sigma=cfg.log_mel_clip_sigma,
        data_dir=data_dir,
    )

    mfcc_meta = _save_feature_set(
        name="mfcc20_delta",
        X_raw=np.stack(mfcc_list).astype(np.float32),
        masks=np.stack(mfcc_masks).astype(bool),
        frame_lengths=np.array(mfcc_lens, dtype=np.int32),
        truncated_flags=np.array(mfcc_trunc, dtype=bool),
        y=y,
        actors=actors,
        intensities=intensities,
        statements=statements,
        filenames=filenames,
        raw_rms=raw_rms,
        trimmed_rms=trimmed_rms,
        raw_durations=raw_durations,
        trimmed_durations=trimmed_durations,
        energy_loss_pct=energy_loss_pct,
        fallback_flags=fallback_flags,
        cfg=cfg,
        channel_names=["mfcc", "delta", "delta_delta"],
        clip_sigma=cfg.delta_clip_sigma,
        data_dir=data_dir,
    )

    manifest = {
        "config": cfg.to_dict(),
        "config_hash": cfg.config_hash(),
        "feature_sets": {
            "log_mel_64": mel_meta,
            "mfcc20_delta": mfcc_meta,
        },
        "total_files": len(records),
        "truncation_events": truncation_events,
        "fallback_events": fallback_events,
    }
    save_json(manifest, data_dir / "manifest.json")
    print(f"Stage 1 datasets written to: {data_dir}")
    return manifest


if __name__ == "__main__":
    build_datasets()
