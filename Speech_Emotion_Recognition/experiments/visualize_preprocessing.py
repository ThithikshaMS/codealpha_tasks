"""Headless preprocessing visualizations (TRAIN Actors 1-16 ONLY)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from experiments.audio_preprocess import extract_log_mel, load_audio, trim_silence_guarded
from experiments.config import DEFAULT_CONFIG, EMOTION_LABELS, ExperimentConfig, get_paths
from experiments.data_loader import load_dev_data
from experiments.utils import list_ravdess_files


def generate_visualizations(cfg: ExperimentConfig = DEFAULT_CONFIG) -> None:
    paths = get_paths(cfg)
    reports_dir = paths["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    # STRICTLY training actors only (1-16)
    records = list_ravdess_files(paths["raw_dataset_dir"], actors=cfg.train_actors)
    by_emotion = {}
    for rec in records:
        audio, _ = load_audio(rec["path"], cfg)
        rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
        emo = rec["emotion_name"]
        if emo not in by_emotion or rms < by_emotion[emo][0]:
            by_emotion[emo] = (rms, rec, audio)

    # 1. Waveforms before vs after trimming
    fig, axes = plt.subplots(len(EMOTION_LABELS), 2, figsize=(15, 16))
    for i, emo in enumerate(EMOTION_LABELS):
        rms, rec, raw = by_emotion[emo]
        trimmed, info = trim_silence_guarded(raw, cfg, top_db=cfg.trim_top_db)
        t_raw = np.arange(len(raw)) / cfg.sample_rate
        t_trim = np.arange(len(trimmed)) / cfg.sample_rate

        axes[i, 0].plot(t_raw, raw, linewidth=0.6, color="#2c5282")
        axes[i, 0].axvspan(info.final_start_sample / cfg.sample_rate, info.final_end_sample / cfg.sample_rate, color="gold", alpha=0.2)
        axes[i, 0].set_title(f"RAW quietest {emo}: {rec['filename']} (RMS={rms:.4f})", fontsize=9)
        axes[i, 0].set_ylabel("Amp")

        axes[i, 1].plot(t_trim, trimmed, linewidth=0.6, color="#2b6cb0")
        axes[i, 1].set_title(
            f"TRIMMED: {info.raw_duration_sec:.2f}s → {info.final_duration_sec:.2f}s "
            f"(E_loss={info.final_energy_loss_pct:.2f}%, fb={info.fallback_used})",
            fontsize=9,
        )
        axes[i, 1].set_xlim(0, t_raw[-1])
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(reports_dir / "waveforms_before_after.png", dpi=180)
    plt.close(fig)

    # 2. Log-Mel Spectrograms before vs after trimming (4 representative emotions)
    pick_emos = ("neutral", "calm", "sad", "angry")
    fig, axes = plt.subplots(len(pick_emos), 2, figsize=(15, 12))
    for i, emo in enumerate(pick_emos):
        _, rec, raw = by_emotion[emo]
        trimmed, info = trim_silence_guarded(raw, cfg, top_db=cfg.trim_top_db)
        mel_raw = extract_log_mel(raw, cfg)[:, :, 0]
        mel_trim = extract_log_mel(trimmed, cfg)[:, :, 0]

        img1 = librosa.display.specshow(mel_raw, sr=cfg.sample_rate, hop_length=cfg.hop_length, x_axis="time", y_axis="mel", fmin=cfg.fmin, fmax=cfg.fmax, ax=axes[i, 0])
        axes[i, 0].axvline(info.final_start_sample / cfg.sample_rate, color="white", linestyle="--", linewidth=1.2)
        axes[i, 0].axvline(info.final_end_sample / cfg.sample_rate, color="white", linestyle="--", linewidth=1.2)
        axes[i, 0].set_title(f"RAW Log-Mel ({emo}): {rec['filename']}", fontsize=9)
        fig.colorbar(img1, ax=axes[i, 0], format="%+2.0f dB")

        img2 = librosa.display.specshow(mel_trim, sr=cfg.sample_rate, hop_length=cfg.hop_length, x_axis="time", y_axis="mel", fmin=cfg.fmin, fmax=cfg.fmax, ax=axes[i, 1])
        axes[i, 1].set_title(f"TRIMMED Log-Mel ({emo}): {mel_trim.shape[1]} frames", fontsize=9)
        fig.colorbar(img2, ax=axes[i, 1], format="%+2.0f dB")

    fig.tight_layout()
    fig.savefig(reports_dir / "spectrograms_before_after.png", dpi=180)
    plt.close(fig)

    # 3. Normalized feature distribution histograms (if built datasets exist)
    mel_file = paths["data_dir"] / "dev_log_mel_64.npz"
    mfcc_file = paths["data_dir"] / "dev_mfcc20_delta.npz"
    if mel_file.is_file() and mfcc_file.is_file():
        dev_mel = load_dev_data("log_mel_64", cfg)
        dev_mfcc = load_dev_data("mfcc20_delta", cfg)
        ti = dev_mel["train_idx"]

        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        vals_mel = np.concatenate([dev_mel["X"][int(i), :, : int(dev_mel["frame_lengths"][int(i)]), 0].ravel() for i in ti])
        axes[0, 0].hist(vals_mel, bins=80, color="#2b6cb0", alpha=0.8)
        axes[0, 0].set_title(f"Log-Mel 64 (train valid): [{vals_mel.min():.2f}, {vals_mel.max():.2f}]σ")

        for ch, ax, color in zip(range(3), [axes[0, 1], axes[1, 0], axes[1, 1]], ["#38a169", "#dd6b20", "#805ad5"]):
            vals = np.concatenate([dev_mfcc["X"][int(i), :, : int(dev_mfcc["frame_lengths"][int(i)]), ch].ravel() for i in ti])
            cname = str(dev_mfcc["channel_names"][ch])
            ax.hist(vals, bins=80, color=color, alpha=0.8)
            ax.set_title(f"MFCC-20 {cname} (train valid): [{vals.min():.2f}, {vals.max():.2f}]σ")
        fig.tight_layout()
        fig.savefig(reports_dir / "feature_distributions.png", dpi=180)
        plt.close(fig)

    print(f"Visualizations saved to: {reports_dir}")


if __name__ == "__main__":
    generate_visualizations()
