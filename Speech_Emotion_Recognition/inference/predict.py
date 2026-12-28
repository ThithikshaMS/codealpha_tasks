"""Reusable inference module for Speech Emotion Recognition.

Loads the winning Stage 2 RBF-SVM model (`models/stage2_best_rbf_svm.joblib`)
and strictly reuses Stage 1 preprocessing (`experiments/audio_preprocess.py`)
and normalization statistics (`experiments/data/norm_stats_mfcc20_delta.npz`).
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import soundfile as sf

from experiments.audio_preprocess import (
    extract_mfcc_delta,
    load_audio,
    maybe_normalize_loudness,
    pad_or_crop_feature,
    trim_silence_guarded,
)
from experiments.build_dataset import _apply_channel_norm
from experiments.config import EMOTION_LABELS, ExperimentConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "stage2_best_rbf_svm.joblib"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "experiments" / "stage2" / "best_model_config.json"

MIN_AUDIO_DURATION_SEC = 0.25
MIN_SIGNAL_RMS = 1e-5
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB safety limit


class ModelArtifactError(RuntimeError):
    """Raised when the trained model, config, or normalization stats cannot be loaded."""


class InvalidAudioError(ValueError):
    """Raised when uploaded or recorded audio cannot be validated or analyzed."""


@dataclass(frozen=True)
class LoadedArtifacts:
    pipeline: object
    best_params: dict
    feature_set: str
    cfg: ExperimentConfig
    config_hash: str
    model_name: str
    model_path: Path
    norm_mean: np.ndarray
    norm_std: np.ndarray
    clip_sigma: Optional[float]


_CACHE: Dict[Tuple[str, str], LoadedArtifacts] = {}


def _build_config_from_dict(raw_cfg: dict) -> ExperimentConfig:
    """Reconstruct ExperimentConfig strictly from saved JSON snapshot."""
    allowed_fields = set(ExperimentConfig.__dataclass_fields__.keys())
    kwargs = {}
    for k, v in raw_cfg.items():
        if k not in allowed_fields:
            continue
        if k in ("trim_sweep_values", "train_actors", "val_actors", "test_actors"):
            kwargs[k] = tuple(v)
        else:
            kwargs[k] = v
    return ExperimentConfig(**kwargs)


def _compute_valid_stats(X_norm: np.ndarray, frame_lengths: np.ndarray) -> np.ndarray:
    """Reuse Stage 2 valid-frame statistics computation without duplicating logic."""
    from experiments.train_stage2 import compute_valid_frame_mfcc_stats

    return compute_valid_frame_mfcc_stats(X_norm, frame_lengths)


def load_artifacts(
    model_path: Path | str = DEFAULT_MODEL_PATH,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    use_cache: bool = True,
) -> LoadedArtifacts:
    """Load and validate model bundle, preprocessing config, and train-only norm stats."""
    model_path = Path(model_path).resolve()
    config_path = Path(config_path).resolve()
    cache_key = (str(model_path), str(config_path))

    if use_cache and cache_key in _CACHE:
        return _CACHE[cache_key]

    if not model_path.is_file():
        raise ModelArtifactError(
            f"Trained model file not found: {model_path}. "
            "Ensure Stage 2 completed successfully and models/stage2_best_rbf_svm.joblib exists."
        )
    if not config_path.is_file():
        raise ModelArtifactError(
            f"Model configuration file not found: {config_path}."
        )

    try:
        with config_path.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
    except Exception as exc:
        raise ModelArtifactError(f"Failed to read model configuration: {exc}") from exc

    norm_rel = meta.get("norm_stats_file")
    if not norm_rel:
        raise ModelArtifactError("Model configuration is missing 'norm_stats_file'.")
    norm_path = (PROJECT_ROOT / norm_rel).resolve()
    if not norm_path.is_file():
        raise ModelArtifactError(
            f"Normalization statistics file not found: {norm_path}."
        )

    try:
        bundle = joblib.load(model_path)
    except Exception as exc:
        raise ModelArtifactError(f"Failed to load model bundle from {model_path}: {exc}") from exc

    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ModelArtifactError("Invalid model bundle format: missing 'pipeline' key.")

    pipeline = bundle["pipeline"]
    if not hasattr(pipeline, "predict_proba"):
        raise ModelArtifactError("Loaded pipeline does not support predict_proba().")

    try:
        with np.load(norm_path, allow_pickle=False) as ns:
            norm_mean = ns["feature_mean"].astype(np.float32)
            norm_std = ns["feature_std"].astype(np.float32)
            raw_clip = float(ns["clip_sigma"])
            stats_hash = str(ns["config_hash"])
    except Exception as exc:
        raise ModelArtifactError(f"Failed to load normalization statistics: {exc}") from exc

    clip_sigma = None if raw_clip < 0 else raw_clip
    cfg = _build_config_from_dict(meta["config"])
    config_hash = str(meta.get("config_hash", cfg.config_hash()))

    if stats_hash and config_hash and stats_hash != config_hash:
        raise ModelArtifactError(
            f"Config hash mismatch between best_model_config.json ({config_hash}) "
            f"and norm_stats ({stats_hash})."
        )

    artifacts = LoadedArtifacts(
        pipeline=pipeline,
        best_params=bundle.get("best_params", {}),
        feature_set=str(bundle.get("feature_set", meta.get("feature_set", "mfcc20_delta"))),
        cfg=cfg,
        config_hash=config_hash,
        model_name=str(meta.get("selected_model_name", "RBF-SVM")),
        model_path=model_path,
        norm_mean=norm_mean,
        norm_std=norm_std,
        clip_sigma=clip_sigma,
    )
    if use_cache:
        _CACHE[cache_key] = artifacts
    return artifacts


def validate_wav_bytes(audio_bytes: bytes) -> dict:
    """Validate raw WAV bytes quickly using soundfile header inspection."""
    if not audio_bytes:
        raise InvalidAudioError("The uploaded audio file is empty (0 bytes).")
    if len(audio_bytes) > MAX_UPLOAD_BYTES:
        raise InvalidAudioError(
            f"File is too large ({len(audio_bytes) / (1024 * 1024):.1f} MB). "
            f"Maximum allowed size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )
    try:
        info = sf.info(io.BytesIO(audio_bytes))
    except Exception as exc:
        raise InvalidAudioError(
            "Unable to read this audio file. Please upload a valid, uncorrupted WAV recording."
        ) from exc

    if info.frames <= 0 or info.samplerate <= 0:
        raise InvalidAudioError("The WAV file contains no audio samples.")
    if info.duration < MIN_AUDIO_DURATION_SEC:
        raise InvalidAudioError(
            f"Audio is too short ({info.duration:.2f}s). Please provide at least {MIN_AUDIO_DURATION_SEC:.2f} seconds of speech."
        )
    return {
        "original_sample_rate": int(info.samplerate),
        "original_channels": int(info.channels),
        "original_duration_sec": float(info.duration),
        "subtype": str(info.subtype),
        "format": str(info.format),
    }


def preprocess_for_inference(
    audio_path: Path | str,
    artifacts: LoadedArtifacts,
) -> Tuple[np.ndarray, dict, np.ndarray, np.ndarray]:
    """Run exact Stage 1 preprocessing + Stage 2 stat extraction on one WAV file.

    Returns:
        stats_vec: (1, 300) float32 feature vector ready for SVM pipeline
        audio_info: dict with waveform/trimming diagnostics
        audio_raw: mono float32 waveform at cfg.sample_rate
        trim_bounds: [start_sample, end_sample] inside audio_raw
    """
    cfg = artifacts.cfg
    path = Path(audio_path)
    if not path.is_file():
        raise InvalidAudioError(f"Audio file not found: {path}")

    try:
        audio_raw, sr = load_audio(path, cfg)
    except Exception as exc:
        raise InvalidAudioError(f"Could not decode WAV audio: {exc}") from exc

    raw_duration = float(len(audio_raw) / sr)
    if raw_duration < MIN_AUDIO_DURATION_SEC:
        raise InvalidAudioError(
            f"Audio is too short ({raw_duration:.2f}s). Please provide at least {MIN_AUDIO_DURATION_SEC:.2f} seconds of speech."
        )

    raw_rms = float(np.sqrt(np.mean(audio_raw.astype(np.float64) ** 2)))
    if not np.isfinite(raw_rms) or raw_rms < MIN_SIGNAL_RMS:
        raise InvalidAudioError(
            "Audio appears completely silent or near-zero energy. Please record or upload clear speech."
        )

    audio_trim, trim_info = trim_silence_guarded(audio_raw, cfg, top_db=cfg.trim_top_db)
    audio_proc = maybe_normalize_loudness(audio_trim, cfg)

    mfcc_d = extract_mfcc_delta(audio_proc, cfg)
    max_frames = int(cfg.max_frames)
    padded, _, valid_frames, truncated = pad_or_crop_feature(
        mfcc_d, max_frames, cfg.overflow_policy
    )

    X_batch = padded[np.newaxis, ...]  # (1, 20, 511, 3)
    fl_batch = np.array([valid_frames], dtype=np.int32)
    X_norm = _apply_channel_norm(
        X_batch,
        fl_batch,
        artifacts.norm_mean,
        artifacts.norm_std,
        clip_sigma=artifacts.clip_sigma,
    )
    stats_vec = _compute_valid_stats(X_norm, fl_batch)

    audio_info = {
        "sample_rate": int(sr),
        "raw_duration_sec": round(raw_duration, 3),
        "trimmed_duration_sec": round(float(trim_info.final_duration_sec), 3),
        "removed_silence_pct": round(float(trim_info.final_removed_pct), 2),
        "energy_loss_pct": round(float(trim_info.final_energy_loss_pct), 4),
        "fallback_used": bool(trim_info.fallback_used),
        "fallback_reason": str(trim_info.fallback_reason),
        "applied_top_db": trim_info.applied_top_db,
        "valid_frames": int(valid_frames),
        "max_frames": max_frames,
        "truncated": bool(truncated),
        "raw_rms": round(raw_rms, 6),
        "trim_start_sec": round(float(trim_info.final_start_sample / sr), 3),
        "trim_end_sec": round(float(trim_info.final_end_sample / sr), 3),
    }
    trim_bounds = np.array([trim_info.final_start_sample, trim_info.final_end_sample], dtype=np.int64)
    return stats_vec, audio_info, audio_raw, trim_bounds


def predict_emotion(
    audio_path: Path | str,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    return_waveform: bool = False,
) -> dict:
    """Predict emotion probabilities for a single WAV file path."""
    artifacts = load_artifacts(model_path=model_path, config_path=config_path)
    stats_vec, audio_info, audio_raw, trim_bounds = preprocess_for_inference(audio_path, artifacts)

    try:
        probs_arr = np.asarray(artifacts.pipeline.predict_proba(stats_vec)[0], dtype=np.float64)
    except Exception as exc:
        raise ModelArtifactError(f"Model prediction failed: {exc}") from exc

    if probs_arr.shape != (len(EMOTION_LABELS),) or not np.all(np.isfinite(probs_arr)):
        raise ModelArtifactError("Model returned invalid probability values.")

    # Normalize defensively against tiny float rounding drift
    prob_sum = float(np.sum(probs_arr))
    if prob_sum > 0.0:
        probs_arr = probs_arr / prob_sum

    pred_idx = int(np.argmax(probs_arr))
    pred_key = EMOTION_LABELS[pred_idx]
    probabilities = {emo: float(probs_arr[i]) for i, emo in enumerate(EMOTION_LABELS)}
    sorted_probs: List[Tuple[str, float]] = sorted(
        probabilities.items(), key=lambda kv: kv[1], reverse=True
    )

    result = {
        "predicted_emotion": pred_key,
        "predicted_label": pred_key.capitalize(),
        "confidence": float(probs_arr[pred_idx]),
        "probabilities": probabilities,
        "sorted_probabilities": sorted_probs,
        "audio_info": audio_info,
        "model_info": {
            "model_name": artifacts.model_name,
            "feature_set": artifacts.feature_set,
            "config_hash": artifacts.config_hash,
            "model_path": str(artifacts.model_path),
            "best_params": artifacts.best_params,
        },
    }
    if return_waveform:
        result["waveform"] = audio_raw
        result["trim_bounds"] = trim_bounds
    return result


def predict_emotion_from_bytes(
    audio_bytes: bytes,
    suffix: str = ".wav",
    model_path: Path | str = DEFAULT_MODEL_PATH,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    return_waveform: bool = False,
) -> dict:
    """Validate and predict emotion from raw WAV bytes (uploads / microphone recordings)."""
    header_info = validate_wav_bytes(audio_bytes)

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = Path(tmp.name)
        result = predict_emotion(
            tmp_path,
            model_path=model_path,
            config_path=config_path,
            return_waveform=return_waveform,
        )
        result["audio_info"].update(header_info)
        return result
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def preview_wav_bytes(
    audio_bytes: bytes,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
) -> dict:
    """Validate uploaded/recorded WAV bytes and return waveform + trim markers for preview."""
    header_info = validate_wav_bytes(audio_bytes)
    artifacts = load_artifacts(model_path=model_path, config_path=config_path)

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = Path(tmp.name)
        audio_raw, sr = load_audio(tmp_path, artifacts.cfg)
        raw_rms = float(np.sqrt(np.mean(audio_raw.astype(np.float64) ** 2)))
        if not np.isfinite(raw_rms) or raw_rms < MIN_SIGNAL_RMS:
            raise InvalidAudioError(
                "Audio appears completely silent or near-zero energy. Please record or upload clear speech."
            )
        _, trim_info = trim_silence_guarded(audio_raw, artifacts.cfg, top_db=artifacts.cfg.trim_top_db)
        return {
            "waveform": audio_raw,
            "sample_rate": int(sr),
            "raw_rms": round(raw_rms, 6),
            "trim_start_sec": float(trim_info.final_start_sample / sr),
            "trim_end_sec": float(trim_info.final_end_sample / sr),
            "trimmed_duration_sec": float(trim_info.final_duration_sec),
            "removed_silence_pct": float(trim_info.final_removed_pct),
            **header_info,
        }
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
