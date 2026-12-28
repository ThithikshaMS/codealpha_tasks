import matplotlib.pyplot as plt
from pathlib import Path
import librosa
import librosa.display
import numpy as np


def load_audio(file_path, sample_rate=22050):
    """
    Load and preprocess a speech audio file.
    """

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    audio, _ = librosa.load(
        file_path,
        sr=sample_rate,
        mono=True
    )

    if audio.size == 0:
        raise ValueError(f"Audio file is empty: {file_path}")

    if not np.all(np.isfinite(audio)):
        raise ValueError(f"Audio contains invalid values: {file_path}")

    return audio, sample_rate


def extract_mfcc(audio, sample_rate, n_mfcc=40,
                 n_fft=2048, hop_length=512):
    """
    Extract MFCC features from a preprocessed audio signal.
    """

    if audio is None or audio.size == 0:
        raise ValueError("Audio signal is empty.")

    if sample_rate <= 0:
        raise ValueError("Invalid sampling rate.")

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length
    )

    if not np.all(np.isfinite(mfcc)):
        raise ValueError("MFCC contains invalid values.")

    return mfcc

def extract_mfcc_delta_features(audio, sample_rate, n_mfcc=40,
                                n_fft=2048, hop_length=512):
    """
    Extract MFCC, delta MFCC and delta-delta MFCC features.

    Returns:
        Shape: (n_mfcc, time_frames, 3)
        Channel 0: MFCC
        Channel 1: Delta MFCC
        Channel 2: Delta-delta MFCC
    """

    # Extract original MFCC features
    mfcc = extract_mfcc(
        audio,
        sample_rate,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length
    )

    # Calculate first-order temporal changes
    delta = librosa.feature.delta(
        mfcc,
        order=1
    )

    # Calculate second-order temporal changes
    delta_delta = librosa.feature.delta(
        mfcc,
        order=2
    )

    # Combine all three feature groups
    features = np.stack(
        [mfcc, delta, delta_delta],
        axis=-1
    )

    if not np.all(np.isfinite(features)):
        raise ValueError("MFCC delta features contain invalid values.")

    return features


if __name__ == "__main__":

    # Locate project directory
    project_root = Path(__file__).resolve().parent.parent

    # Audio file path
    audio_file = (
        project_root
        / "dataset"
        / "Actor_01"
        / "03-01-01-01-01-01-01.wav"
    )

    # Load audio
    audio, sr = load_audio(audio_file)

    print("Audio loaded successfully!")
    print("Sampling Rate:", sr, "Hz")
    print("Duration:", round(len(audio) / sr, 2), "seconds")
    print("Number of Samples:", len(audio))
    print("Amplitude Range:", (audio.min(), audio.max()))

    # Visualize waveform
    time = np.arange(len(audio)) / sr

    plt.figure(figsize=(12, 4))
    plt.plot(time, audio)
    plt.title("RAVDESS Speech Audio Waveform")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Extract MFCC features
    mfcc_features = extract_mfcc(
        audio,
        sr,
        n_mfcc=40
    )

    print("\nMFCC Extraction Successful!")
    print("MFCC Shape:", mfcc_features.shape)
    print("Number of MFCC Coefficients:", mfcc_features.shape[0])
    print("Number of Time Frames:", mfcc_features.shape[1])

    # Visualize MFCC features
    plt.figure(figsize=(12, 5))

    librosa.display.specshow(
        mfcc_features,
        x_axis="time",
        sr=sr,
        hop_length=512,
        cmap="viridis"
    )

    plt.colorbar(format="%+2.0f")
    plt.title("MFCC Feature Visualization")
    plt.xlabel("Time")
    plt.ylabel("MFCC Coefficients")

    plt.tight_layout()
    plt.show()
