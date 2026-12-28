"""Audio loading, safeguarded silence trimming, and independent feature extraction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import librosa
import numpy as np

from experiments.config import ExperimentConfig


@dataclass(frozen=True)
class TrimInfo:
    requested_top_db: float
    applied_top_db: Optional[float]  # None means fell back to full untrimmed signal
    raw_samples: int
    raw_duration_sec: float
    raw_rms: float
    raw_total_energy: float
    candidate_start_sample: int
    candidate_end_sample: int
    candidate_duration_sec: float
    candidate_energy_loss_pct: float
    final_start_sample: int
    final_end_sample: int
    final_duration_sec: float
    final_removed_pct: float
    final_energy_loss_pct: float
    fallback_used: bool
    fallback_reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def load_audio(file_path: Path, cfg: ExperimentConfig) -> Tuple[np.ndarray, int]:
    """Load WAV as mono float32 at cfg.sample_rate and validate finiteness."""
    file_path = Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    audio, _ = librosa.load(str(file_path), sr=cfg.sample_rate, mono=cfg.mono)
    audio = np.asarray(audio, dtype=np.float32)

    if audio.size == 0:
        raise ValueError(f"Audio file is empty: {file_path}")
    if not np.all(np.isfinite(audio)):
        raise ValueError(f"Audio contains NaN/Inf values: {file_path}")
    return audio, cfg.sample_rate


def compute_signal_energy(audio: np.ndarray) -> float:
    """Compute exact sum of squared samples in float64 to avoid rounding drift."""
    arr = np.asarray(audio, dtype=np.float64)
    return float(np.dot(arr, arr))


def _apply_trim_with_collar(
    audio: np.ndarray,
    top_db: float,
    frame_length: int,
    hop_length: int,
    collar_samples: int,
) -> Tuple[int, int]:
    """Return [start, end) sample indices after librosa.effects.trim + safety collar."""
    _, (start, end) = librosa.effects.trim(
        audio,
        top_db=top_db,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    n = len(audio)
    start = max(0, int(start) - collar_samples)
    end = min(n, int(end) + collar_samples)
    if end <= start:
        return 0, n
    return start, end


def trim_silence_guarded(
    audio: np.ndarray,
    cfg: ExperimentConfig,
    top_db: Optional[float] = None,
) -> Tuple[np.ndarray, TrimInfo]:
    """Trim leading/trailing silence with collar and duration/energy-loss safeguards.

    Energy loss is computed strictly from actual removed signal energy:
        energy_loss_pct = 100 * (1 - sum(trimmed^2) / sum(raw^2))

    If the requested threshold leaves audio shorter than `cfg.min_trimmed_sec`
    or removes more than `cfg.max_energy_loss_pct` of total original energy,
    step up `top_db` by `cfg.trim_fallback_step_db` up to `cfg.trim_fallback_max_db`.
    If still violated, fall back to the full untrimmed recording.
    """
    sr = cfg.sample_rate
    req_db = float(cfg.trim_top_db if top_db is None else top_db)
    n = len(audio)
    raw_duration = n / sr
    total_energy = compute_signal_energy(audio)
    raw_rms = float(np.sqrt(total_energy / max(n, 1)))

    if total_energy <= 0.0:
        info = TrimInfo(
            requested_top_db=req_db,
            applied_top_db=None,
            raw_samples=n,
            raw_duration_sec=raw_duration,
            raw_rms=0.0,
            raw_total_energy=0.0,
            candidate_start_sample=0,
            candidate_end_sample=n,
            candidate_duration_sec=raw_duration,
            candidate_energy_loss_pct=0.0,
            final_start_sample=0,
            final_end_sample=n,
            final_duration_sec=raw_duration,
            final_removed_pct=0.0,
            final_energy_loss_pct=0.0,
            fallback_used=True,
            fallback_reason="zero_energy_signal",
        )
        return audio.copy(), info

    def _eval_threshold(db: float) -> Tuple[int, int, float, float]:
        s, e = _apply_trim_with_collar(
            audio,
            top_db=db,
            frame_length=cfg.n_fft,
            hop_length=cfg.hop_length,
            collar_samples=cfg.collar_samples,
        )
        kept_energy = compute_signal_energy(audio[s:e])
        loss_pct = max(0.0, 100.0 * (1.0 - kept_energy / total_energy))
        dur = (e - s) / sr
        return s, e, dur, loss_pct

    cand_s, cand_e, cand_dur, cand_loss = _eval_threshold(req_db)

    reasons = []
    if cand_dur < cfg.min_trimmed_sec:
        reasons.append(f"duration_below_min({cand_dur:.3f}s<{cfg.min_trimmed_sec:.3f}s)")
    if cand_loss > cfg.max_energy_loss_pct:
        reasons.append(f"energy_loss_above_max({cand_loss:.2f}%>{cfg.max_energy_loss_pct:.2f}%)")

    if not reasons:
        info = TrimInfo(
            requested_top_db=req_db,
            applied_top_db=req_db,
            raw_samples=n,
            raw_duration_sec=raw_duration,
            raw_rms=raw_rms,
            raw_total_energy=total_energy,
            candidate_start_sample=cand_s,
            candidate_end_sample=cand_e,
            candidate_duration_sec=cand_dur,
            candidate_energy_loss_pct=cand_loss,
            final_start_sample=cand_s,
            final_end_sample=cand_e,
            final_duration_sec=cand_dur,
            final_removed_pct=100.0 * (1.0 - (cand_e - cand_s) / n),
            final_energy_loss_pct=cand_loss,
            fallback_used=False,
            fallback_reason="",
        )
        return audio[cand_s:cand_e].copy(), info

    # Fallback: try progressively gentler thresholds (higher top_db)
    cur_db = req_db + cfg.trim_fallback_step_db
    while cur_db <= cfg.trim_fallback_max_db + 1e-9:
        s, e, dur, loss = _eval_threshold(cur_db)
        if dur >= cfg.min_trimmed_sec and loss <= cfg.max_energy_loss_pct:
            info = TrimInfo(
                requested_top_db=req_db,
                applied_top_db=float(cur_db),
                raw_samples=n,
                raw_duration_sec=raw_duration,
                raw_rms=raw_rms,
                raw_total_energy=total_energy,
                candidate_start_sample=cand_s,
                candidate_end_sample=cand_e,
                candidate_duration_sec=cand_dur,
                candidate_energy_loss_pct=cand_loss,
                final_start_sample=s,
                final_end_sample=e,
                final_duration_sec=dur,
                final_removed_pct=100.0 * (1.0 - (e - s) / n),
                final_energy_loss_pct=loss,
                fallback_used=True,
                fallback_reason=";".join(reasons) + f"->relaxed_top_db_{cur_db:.0f}",
            )
            return audio[s:e].copy(), info
        cur_db += cfg.trim_fallback_step_db

    # Final fallback: preserve entire original recording
    info = TrimInfo(
        requested_top_db=req_db,
        applied_top_db=None,
        raw_samples=n,
        raw_duration_sec=raw_duration,
        raw_rms=raw_rms,
        raw_total_energy=total_energy,
        candidate_start_sample=cand_s,
        candidate_end_sample=cand_e,
        candidate_duration_sec=cand_dur,
        candidate_energy_loss_pct=cand_loss,
        final_start_sample=0,
        final_end_sample=n,
        final_duration_sec=raw_duration,
        final_removed_pct=0.0,
        final_energy_loss_pct=0.0,
        fallback_used=True,
        fallback_reason=";".join(reasons) + "->kept_untrimmed",
    )
    return audio.copy(), info


def maybe_normalize_loudness(audio: np.ndarray, cfg: ExperimentConfig) -> np.ndarray:
    """Optionally apply RMS loudness normalization (disabled by default)."""
    if not cfg.loudness_norm:
        return audio
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    if rms < 1e-8:
        return audio
    scaled = audio * (cfg.loudness_target_rms / rms)
    peak = float(np.max(np.abs(scaled)))
    if peak > 0.99:
        scaled = scaled * (0.99 / peak)
    return scaled.astype(np.float32)


def extract_log_mel(audio: np.ndarray, cfg: ExperimentConfig) -> np.ndarray:
    """Extract 64-bin Log-Mel spectrogram with shape (n_mels, time_frames, 1)."""
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=cfg.sample_rate,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        win_length=cfg.win_length,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=cfg.fmax,
        power=2.0,
    )
    ref = np.max if cfg.mel_ref_mode == "max" else 1.0
    log_mel = librosa.power_to_db(mel, ref=ref, amin=cfg.mel_amin).astype(np.float32)
    if not np.all(np.isfinite(log_mel)):
        raise ValueError("Log-Mel spectrogram contains NaN/Inf values.")
    return log_mel[..., np.newaxis]


def extract_mfcc_delta(audio: np.ndarray, cfg: ExperimentConfig) -> np.ndarray:
    """Extract MFCC-20 + delta + delta-delta with shape (n_mfcc, time_frames, 3)."""
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=cfg.sample_rate,
        n_mfcc=cfg.n_mfcc,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        win_length=cfg.win_length,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=cfg.fmax,
    ).astype(np.float32)

    n_frames = mfcc.shape[1]
    width = cfg.delta_width
    if n_frames < width:
        width = n_frames if n_frames % 2 == 1 else max(3, n_frames - 1)

    delta = librosa.feature.delta(mfcc, width=width, order=1, mode=cfg.delta_mode).astype(np.float32)
    delta_delta = librosa.feature.delta(mfcc, width=width, order=2, mode=cfg.delta_mode).astype(np.float32)

    features = np.stack([mfcc, delta, delta_delta], axis=-1).astype(np.float32)
    if not np.all(np.isfinite(features)):
        raise ValueError("MFCC delta features contain NaN/Inf values.")
    return features


def extract_summary_metadata(audio_raw: np.ndarray, audio_trimmed: np.ndarray, cfg: ExperimentConfig) -> Dict[str, float]:
    """Compute utterance-level raw/trimmed acoustic summaries (for inspection & future baselines)."""
    raw_rms = float(np.sqrt(np.mean(audio_raw.astype(np.float64) ** 2)))
    trim_rms = float(np.sqrt(np.mean(audio_trimmed.astype(np.float64) ** 2)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=audio_trimmed, frame_length=cfg.n_fft, hop_length=cfg.hop_length)))
    return {
        "raw_rms": raw_rms,
        "trimmed_rms": trim_rms,
        "trimmed_zcr_mean": zcr,
    }


def pad_or_crop_feature(
    feature: np.ndarray,
    max_frames: int,
    overflow_policy: str = "center_crop",
) -> Tuple[np.ndarray, np.ndarray, int, bool]:
    """Pad or crop a (freq, time, channels) array to (freq, max_frames, channels).

    Returns:
        padded: float32 array of shape (freq, max_frames, channels)
        mask: bool array of shape (max_frames,) where True marks valid frames
        valid_frames: number of valid frames in output
        truncated: True if original length exceeded max_frames
    """
    freq, n_frames, channels = feature.shape
    truncated = False
    if n_frames > max_frames:
        truncated = True
        if overflow_policy == "center_crop":
            start = (n_frames - max_frames) // 2
            feature = feature[:, start : start + max_frames, :]
        elif overflow_policy == "right_truncate":
            feature = feature[:, :max_frames, :]
        else:
            raise ValueError(f"Unknown overflow_policy: {overflow_policy}")
        n_frames = max_frames

    padded = np.zeros((freq, max_frames, channels), dtype=np.float32)
    padded[:, :n_frames, :] = feature.astype(np.float32)
    mask = np.zeros((max_frames,), dtype=bool)
    mask[:n_frames] = True
    return padded, mask, int(n_frames), truncated
