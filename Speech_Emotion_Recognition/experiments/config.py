"""Centralized, immutable configuration for the Stage 1 SER pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Optional, Tuple


EMOTION_LABELS: Tuple[str, ...] = (
    "neutral",
    "calm",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgust",
    "surprised",
)

EMOTION_CODE_TO_ID = {f"{idx + 1:02d}": idx for idx in range(len(EMOTION_LABELS))}


@dataclass(frozen=True)
class ExperimentConfig:
    # Reproducibility
    seed: int = 42

    # Audio settings
    sample_rate: int = 16000
    mono: bool = True

    # STFT / framing settings (25 ms window, 10 ms hop at 16 kHz)
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160
    fmin: float = 50.0
    fmax: float = 8000.0

    # Feature dimensions (independent feature sets)
    n_mels: int = 64
    mel_ref_mode: str = "fixed"  # "fixed" preserves loudness across clips; "max" peaks each clip at 0 dB
    mel_amin: float = 1e-10
    n_mfcc: int = 20
    delta_width: int = 9
    delta_mode: str = "interp"

    # Optional loudness normalization (kept False in Stage 1 to preserve arousal loudness cues)
    loudness_norm: bool = False
    loudness_target_rms: float = 0.05

    # Optional outlier clipping after z-score normalization (None = disabled pending inspection)
    log_mel_clip_sigma: Optional[float] = None
    delta_clip_sigma: Optional[float] = None

    # Silence trimming settings (initial values; finalized after train-only sweep)
    trim_top_db: float = 30.0
    trim_sweep_values: Tuple[float, ...] = (25.0, 30.0, 35.0, 40.0)
    trim_collar_ms: float = 120.0
    min_trimmed_sec: float = 0.6
    max_energy_loss_pct: float = 5.0
    trim_fallback_step_db: float = 5.0
    trim_fallback_max_db: float = 50.0

    # Max duration approved by user (fixed constant; not tuned on val/test)
    max_duration_sec: Optional[float] = 5.1  # 511 frames at 16 kHz / 160 hop (10 ms)
    overflow_policy: str = "center_crop"  # "center_crop" or "right_truncate" if a clip ever exceeds max_duration_sec

    # Speaker-independent splits (test actors remain strictly locked during development)
    train_actors: Tuple[int, ...] = tuple(range(1, 17))
    val_actors: Tuple[int, ...] = tuple(range(17, 21))
    test_actors: Tuple[int, ...] = tuple(range(21, 25))

    # Relative directory names
    raw_dataset_relpath: str = "dataset"
    experiments_relpath: str = "experiments"
    data_subdir: str = "data"
    reports_subdir: str = "reports"

    @property
    def max_frames(self) -> Optional[int]:
        if self.max_duration_sec is None:
            return None
        return int(round(self.max_duration_sec * self.sample_rate / self.hop_length)) + 1

    @property
    def collar_samples(self) -> int:
        return int(round(self.trim_collar_ms * 1e-3 * self.sample_rate))

    @property
    def min_trimmed_samples(self) -> int:
        return int(round(self.min_trimmed_sec * self.sample_rate))

    def to_dict(self) -> dict:
        data = asdict(self)
        data["max_frames"] = self.max_frames
        data["emotion_labels"] = list(EMOTION_LABELS)
        return data

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def config_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


DEFAULT_CONFIG = ExperimentConfig()


def get_paths(cfg: ExperimentConfig = DEFAULT_CONFIG) -> dict:
    """Resolve all project and Stage 1 experiment paths relative to project root."""
    project_root = Path(__file__).resolve().parent.parent
    exp_root = project_root / cfg.experiments_relpath
    data_dir = exp_root / cfg.data_subdir
    reports_dir = exp_root / cfg.reports_subdir
    return {
        "project_root": project_root,
        "raw_dataset_dir": project_root / cfg.raw_dataset_relpath,
        "experiments_dir": exp_root,
        "data_dir": data_dir,
        "reports_dir": reports_dir,
    }
