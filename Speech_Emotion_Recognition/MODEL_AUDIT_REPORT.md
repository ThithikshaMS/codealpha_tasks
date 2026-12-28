# Speech Emotion Recognition — Project & Model Audit Report

**Audit Date:** 2026-12-28  
**Project Root:** `c:\Users\LENOVO\Speech_Emotion_Recognition`  
**Audit Scope:** Read-only inspection of all 14 Python scripts in `src/`, 6 processed `.npz` datasets, 1,440 raw RAVDESS `.wav` files (metadata + 120-file silence/amplitude sample), 3 saved `.keras` models (architecture + evaluation only), 3 training history CSVs, and 1 validation confusion matrix PNG.  
**Modifications Made:** None to any existing files. No training was executed. No frontend was created.

---

## Executive Summary

Your dataset split and normalization logic are **fundamentally clean with respect to data leakage**: there is **zero speaker overlap** between Train (Actors 1–16), Validation (Actors 17–20), and Test (Actors 21–24), genders are balanced 50/50 in every split, and feature normalization statistics (`mean`, `std`) are computed strictly on **valid (unpadded) training frames only**.

However, all three saved models are severely bottlenecked by **signal/padding issues, sequence-modeling flaws, optimization instability, and missing regularization**:

| Saved Model | Saved Checkpoint Epoch | Val Loss | Val Acc | Val Macro-F1 | Test Loss | Test Acc | Test Macro-F1 | Train–Val Acc Gap (Final Epoch) | Failure Mode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| [best_emotion_cnn.keras](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/models/best_emotion_cnn.keras) | 1 / 13 | 2.0491 | 15.83% | 0.0893 | 2.0499 | 13.75% | 0.0533 | 30.73 pp (ep 13) | Overfits immediately from epoch 2; saved epoch-1 checkpoint predicts only 4 of 8 classes (`happy`: 137/240). |
| [best_emotion_cnn_lstm.keras](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/models/best_emotion_cnn_lstm.keras) | 49 / 59 | 1.5790 | **36.67%** *(ep 48 peaked at 38.33%)* | 0.3266 | 1.6586 | **34.58%** | **0.2495** | 25.63 pp (ep 59) | Stuck at chance for epochs 1–12; later learns coarse arousal (calm/neutral vs angry/happy) but collapses on `sad` (6% recall), `fearful` (6% recall), `surprised` (9% recall). |
| [best_emotion_cnn_lstm_delta.keras](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/models/best_emotion_cnn_lstm_delta.keras) | 3 / 13 | 2.0749 | **13.33%** *(ep 4/5/7/13 hit 13.75%)* | **0.0294** | Not evaluated | Not evaluated | Not evaluated | 0.10 pp (ep 13) | **Total single-class collapse:** predicts `disgust` for **240/240** validation samples (probability std = 0.0003–0.0016). |

> **Key Discrepancy Note:** The reported `38.33%` validation accuracy for CNN-LSTM corresponds to **epoch 48** (`val_loss = 1.6095`), whereas the saved model [best_emotion_cnn_lstm.keras](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/models/best_emotion_cnn_lstm.keras) monitors `val_loss` and actually saved **epoch 49** (`val_loss = 1.5790`, `val_accuracy = 36.67%`). Similarly, the reported `13.75%` for the delta model occurred at epochs 4, 5, 7, and 13, whereas [best_emotion_cnn_lstm_delta.keras](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/models/best_emotion_cnn_lstm_delta.keras) saved **epoch 3** (`val_loss = 2.0749`, `val_accuracy = 13.33%`).

The three highest-leverage root causes are:
1. **~65% of every model input is non-speech (silence + zero-padding):** RAVDESS clips average **50.2% leading/trailing silence** (median **52.8%**, sampled at `top_db=30`), plus **29.87% trailing zero-padding** to reach `max_frames = 228`. After two `MaxPooling2D((2,2))` layers, the `LSTM(64, return_sequences=False)` reads trailing silence and ~17 timesteps of pure zeros *last*, with **no masking or attention pooling**, forcing emotional cues to survive ~26 irrelevant timesteps to reach the classifier.
2. **Severe architectural & optimization mismatch:** `77.8%` of CNN-LSTM parameters (`344,320 / 442,568`) live in a single unregularized `LSTM(64)` receiving flattened `1,280`-dim vectors on only `960` training clips (~461 params per clip). Both CNN-LSTM models get trapped in a flat saddle plateau for ~12 epochs; `train_cnn_lstm_delta.py` stops via `EarlyStopping(patience=10)` at epoch 13 right before symmetry can break.
3. **Zero augmentation, narrow MFCC-only features, and extreme delta spikes:** No SpecAugment/noise/pitch/time-shift exists for only 16 training speakers speaking 2 fixed sentences. High-order MFCCs (20–39) add speaker/noise sensitivity while explicit prosody (pitch/F0, energy, spectral features) is omitted. Z-scoring `delta` and `delta_delta` over ~50% silent frames shrinks `std` and creates onset/offset spikes up to **`-11.88σ` to `+10.21σ`**.

---

## 1. Environment & Project Inventory

### Runtime Environment (`venv`)
| Package | Installed Version | Notes |
| :--- | :--- | :--- |
| Python | 3.13.17 | Windows x64 |
| TensorFlow / Keras | 2.22.1 / 3.16.0 | Active training framework |
| NumPy / SciPy | 2.5.5 / 1.18.1 | Array & signal ops |
| Librosa / SoundFile | 1.1.0 / 0.14.0 | Audio loading & MFCC extraction |
| Scikit-learn / Pandas | 1.10.0 / 3.1.2 | Metrics, class weights, history CSVs |
| Matplotlib / Seaborn | 3.11.2 / 0.13.2 | Plotting |
| PyTorch / torchaudio / transformers | **Not installed** | Required only if testing Hugging Face pretrained speech models (HuBERT/WavLM/wav2vec2) |

### Python Source Files (`src/`)
| File | Lines | Role | Key Observations |
| :--- | :---: | :--- | :--- |
| [audio_processing.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/audio_processing.py) | 166 | Load audio; extract MFCC & MFCC+delta+delta-delta | No silence trimming, no loudness normalization, no pre-emphasis, no prosodic/mel features; `delta()` uses defaults (`width=9`, `mode='interp'`) across silence. |
| [prepare_dataset.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/prepare_dataset.py) | 140 | Extracts delta dataset from raw WAVs → `ravdess_mfcc_delta_dataset.npz` | **Overwrote original 1-ch MFCC builder** — no script currently reproduces `ravdess_mfcc_dataset.npz`. Pads to global `max_frames` across all splits. |
| [validate_and_split.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/validate_and_split.py) | 130 | Validates 1-ch MFCC `.npz` and saves actor-based split → `dataset_splits.npz` | Solid assertions (shapes, finiteness, filename-to-label/actor checks, disjoint actors). |
| [split_delta_dataset.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/split_delta_dataset.py) | 67 | Saves identical actor-based split → `delta_dataset_splits.npz` | Duplicates `validate_and_split.py` without filename/label/finiteness checks; `y` loaded on line 22 is unused. |
| [normalize_dataset.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/normalize_dataset.py) | 119 | Per-coefficient z-score norm on train valid frames → `ravdess_mfcc_normalized.npz` | Leakage-free; keeps padded positions at `0.0`; uses `allow_pickle=False`. |
| [normalize_delta_dataset.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/normalize_delta_dataset.py) | 138 | Per-coeff, per-channel z-score norm on train valid frames → `ravdess_mfcc_delta_normalized.npz` | Leakage-free; keeps padding at `0.0`; slow nested Python loops; uses default `allow_pickle` (no `False`). |
| [diagnose_dataset.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/diagnose_dataset.py) | 100 | Prints class counts, frame lengths, norm check, actors for 1-ch dataset | Only checks original 1-ch dataset; does not check silence, amplitude variance, delta outliers, or val/test shift. |
| [model.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/model.py) | 62 | Builds 2D CNN (`102,344` params) | Uses BN → ReLU; `GlobalAveragePooling2D` collapses both frequency and time (including padding/silence). |
| [model_cnn_lstm.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/model_cnn_lstm.py) | 61 | Builds Sequential CNN-LSTM (`442,568` params) | ReLU → BN (inconsistent with `model.py`); no pooling before Flatten; no masking; unregularized `LSTM(64)` = 77.8% of params. |
| [model_cnn_lstm_delta.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/model_cnn_lstm_delta.py) | 61 | Builds Functional CNN-LSTM (`443,144` params) | Same architecture as `model_cnn_lstm.py` except 3 input channels and Functional API; duplicate code. |
| [train.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/train.py) | 223 | Trains CNN, saves history & evaluates test set | Sets `SEED=42`; uses **relative paths** (fails if run outside root); `lr=1e-3`, `epochs=100`, `patience=12`. |
| [train_cnn_lstm.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/train_cnn_lstm.py) | 154 | Trains CNN-LSTM, saves history & evaluates test set | **No random seed**; `import pandas as pd` mid-file (line 114); `lr=5e-4`, `epochs=60`, `patience=10`; no `mode="min"` explicit. |
| [train_cnn_lstm_delta.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/train_cnn_lstm_delta.py) | 177 | Trains delta CNN-LSTM, saves history | **No random seed**; `allow_pickle=True`; loads splits from separate file; hardcodes `(40, 228, 3)` & `8`; **no test eval or classification report**; prints `max(val_acc)` instead of best `val_loss` epoch's accuracy. |
| [evaluate_validation.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/evaluate_validation.py) | 80 | Evaluates `best_emotion_cnn_lstm.keras` on val set & saves confusion matrix | Hardcoded to 1 model/dataset; no CLI args; no test/delta/CNN eval; blocks on `plt.show()`. |

### Other Project Artifacts
- **Raw dataset (`dataset/Actor_01`–`Actor_24`):** 1,440 `.wav` files (all modality `03` audio-only, vocal channel `01` speech, 48 kHz, 16-bit PCM). **1,435 mono, 5 stereo** (`librosa.load(..., mono=True)` downmixes the 5 stereo files safely).
- **Processed datasets (`dataset/processed/`):** `ravdess_mfcc_dataset.npz`, `dataset_splits.npz`, `ravdess_mfcc_normalized.npz`, `ravdess_mfcc_delta_dataset.npz`, `delta_dataset_splits.npz`, `ravdess_mfcc_delta_normalized.npz`. Verified: identical filename/label/actor/frame-length order and identical split indices across both pipelines.
- **Saved models (`models/`):** `best_emotion_cnn.keras` (1.30 MB), `best_emotion_cnn_lstm.keras` (5.39 MB), `best_emotion_cnn_lstm_delta.keras` (5.40 MB).
- **Saved results (`results/`):** `training_history.csv`, `cnn_lstm_training_history.csv`, `cnn_lstm_delta_training_history.csv`, `cnn_lstm_validation_confusion_matrix.png`.
- **Missing artifacts:** No `requirements.txt`/`pyproject.toml`, no README, no test confusion matrices, no CNN or delta validation reports, no inference script, and no script reproducing `ravdess_mfcc_dataset.npz`.

---

## 2. End-to-End Pipeline Architecture

```mermaid
flowchart TD
    A["Raw RAVDESS WAVs (1,440 files)<br/>48 kHz, 2.94–5.27 s, ~50% silence"] --> B["audio_processing.py<br/>librosa.load(sr=22050, mono=True)<br/>No trim, no loudness norm"]
    B --> C1["Missing original script!<br/>(ravdess_mfcc_dataset.npz)<br/>Shape: (1440, 40, 228, 1)"]
    B --> C2["prepare_dataset.py<br/>extract_mfcc_delta_features<br/>Shape: (1440, 40, 228, 3)"]
    C1 --> S1["validate_and_split.py<br/>dataset_splits.npz<br/>Tr:1-16 | Va:17-20 | Te:21-24"]
    C2 --> S2["split_delta_dataset.py<br/>delta_dataset_splits.npz<br/>(identical indices)"]
    C1 & S1 --> N1["normalize_dataset.py<br/>ravdess_mfcc_normalized.npz<br/>per-MFCC z-score on train valid frames"]
    C2 & S2 --> N2["normalize_delta_dataset.py<br/>ravdess_mfcc_delta_normalized.npz<br/>per-MFCC, per-channel z-score"]
    N1 --> T1["train.py → best_emotion_cnn.keras<br/>(seed=42, evals test)"]
    N1 --> T2["train_cnn_lstm.py → best_emotion_cnn_lstm.keras<br/>(no seed, evals test)"]
    N2 --> T3["train_cnn_lstm_delta.py → best_emotion_cnn_lstm_delta.keras<br/>(no seed, no test eval)"]
    T2 --> EV["evaluate_validation.py<br/>val classification report + CM PNG"]
```

---

## 3. Data Quality, Leakage, Preprocessing & Padding Audit

### 3.1 Data Leakage Verification (Clean vs. Caveats)
| Check | Result | Detail |
| :--- | :---: | :--- |
| Speaker overlap across splits | **PASS (No leakage)** | Train: Actors 1–16 (960 files, 8M/8F). Val: Actors 17–20 (240 files, 2M/2F). Test: Actors 21–24 (240 files, 2M/2F). |
| Feature normalization leakage | **PASS (No leakage)** | Both normalization scripts compute `mean`/`std` strictly from `train_idx` and slice `:frame_lengths[i]`. Padded frames remain exactly `0.0` (verified `max |pad| = 0.0` in both normalized `.npz` files). |
| Filename-to-label/actor integrity | **PASS** | All 1,440 files match RAVDESS naming (`03-01-emotion-intensity-statement-rep-actor`), matching `y` and `actors` in both pipelines. |
| Global `max_frames` dependency | **Minor caveat** | `max_frames = 228` comes from **one validation file** (`03-01-07-02-01-02-19.wav`, Actor 19, disgust, 5.27 s). Negligible leakage impact, but best replaced with a fixed config length derived from training data / trimmed duration. |
| Test set re-use inside training scripts | **Process risk** | `train.py` and `train_cnn_lstm.py` evaluate `X_test` immediately at the end of training. Repeatedly inspecting test accuracy while iterating creates *human-in-the-loop test leakage*. Lock Actors 21–24 until final model selection. |
| Small validation/test speaker count | **High variance risk** | Only 4 actors in Val (16 `neutral`, 32 per other class) and 4 actors in Test. One actor = 25% of split score; 1 misclassified `neutral` file shifts class recall by **6.25%**. |

### 3.2 Raw Audio & Dataset Characteristics
- **Class imbalance (structural to RAVDESS):** `neutral` has **96 files total** (64 train / 16 val / 16 test) because `neutral` exists **only at `normal` intensity (`01`)**, whereas the other 7 emotions each have **192 files** (96 `normal` + 96 `strong`). Balanced class weights are `neutral = 1.875`, others `= 0.9375`.
- **Two fixed spoken sentences:** Every actor repeats only 2 sentences (`statement 01` = 720 files, `statement 02` = 720 files) × 2 repetitions. Models can memorize sentence-level prosodic templates alongside speaker identity.
- **Huge RMS amplitude variation (112.3×):** Across 120 evenly sampled raw files, RMS ranges from **`0.00090`** to **`0.10105`** (p10=`0.00309`, median=`0.00893`, p90=`0.03557`). *(Note: loudness partially correlates with emotion arousal — e.g., angry vs. calm/sad — so blind per-file peak normalization trades away some energy cues unless utterance-level energy statistics are preserved separately.)*
- **Split-level domain shift:** On normalized valid frames:
  - Train: global `mean = 0.0000`, `std = 1.0000`
  - Val: global `mean = +0.0094`, `std = 1.0056`
  - Test: global `mean = -0.1139`, `std = 1.0027` (`MFCC 0 mean = +0.0614, std = 0.9631`)  
  Per-speaker/recording differences across only 4 unseen actors create noticeable feature distribution shifts.
- **Length variation by emotion & actor:** Mean frame lengths range from `150.7` (`surprised`) and `151.4` (`neutral`) to `167.3` (`angry`) and `170.3` (`disgust`). Because `prepare_dataset.py` preserves raw untrimmed length, models can partially correlate utterance length/trailing zero position with emotion or speaker (e.g., Actor 13 averages `143.9` frames vs. Actor 24 at `170.8` frames).

### 3.3 The Silence + Zero-Padding Problem (Critical)
Measured across all 1,440 processed files and 120 evenly sampled raw WAVs (`librosa.effects.trim`, `top_db=30`):

| Metric | Value |
| :--- | :--- |
| Valid frame length (min / median / mean / p90 / max) | `127` / `159` / `159.89` / `179` / `228` |
| Average zero-padded frames out of 228 | **`68.11` frames (`29.87%`)** |
| Recordings with ≥25% pure zero-padding (`≤171` frames) | **`1,151 / 1,440` (`79.9%`)** |
| Leading silence (`top_db=30`) | min `0.02 s`, median **`0.98 s`**, mean `0.94 s`, max `1.32 s` |
| Trailing silence (`top_db=30`) | min `0.00 s`, median **`0.94 s`**, mean `0.90 s`, max `1.14 s` |
| % of valid audio that is leading/trailing silence (`top_db=30`) | median **`52.8%`**, mean **`50.2%`**, max **`62.9%`** |
| % of valid audio that is leading/trailing silence (`top_db=25`) | median **`53.6%`**, mean **`52.0%`**, max **`63.7%`** |

For the median recording (`159` valid frames padded to `228`), after two `MaxPooling2D((2,2))` layers (`228 → 114 → 57` timesteps):
```
Timesteps  0 –  9 (~18%): Leading silence
Timesteps 10 – 30 (~37%): ACTUAL SPEECH
Timesteps 31 – 39 (~16%): Trailing silence
Timesteps 40 – 56 (~30%): PURE ZERO-PADDING
```
**Roughly 63–65% of the tensor is silence or zero-padding**, and the LSTM reads **~26 non-speech timesteps at the very end** before outputting `h_56` to the classifier!

### 3.4 Delta & Delta-Delta Normalization / Outlier Issue
| Channel | Raw Mean / Std | Raw Min / Max | Per-Coeff Raw Std Range | Normalized Train Min / Max |
| :--- | :---: | :---: | :---: | :---: |
| `mfcc` (ch 0) | `-14.30 / 98.43` | `-1087.27 / 238.08` | `6.29 – 203.74` *(MFCC 0 = 203.74)* | `-6.39 / +10.03` |
| `delta` (ch 1) | `+0.0036 / 3.49` | `-59.13 / +92.22` | `1.06 – 16.09` | **`-10.23 / +9.53`** |
| `delta_delta` (ch 2) | `-0.0011 / 1.81` | `-48.12 / +45.37` | `0.68 – 7.82` | **`-11.88 / +10.21`** |

Because ~50% of valid frames are near-silent (`delta ≈ 0`, `delta_delta ≈ 0`), computing `std` across all valid frames artificially shrinks the denominator. Speech onset/offset transitions then produce extreme values up to **±11.88σ**, which destabilize early gradients and `BatchNormalization` running statistics.

### 3.5 Code Bugs & Inconsistencies Found
1. **Unreproducible original 1-ch dataset:** [prepare_dataset.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/prepare_dataset.py) generates the 3-channel delta `.npz`; the script that produced `ravdess_mfcc_dataset.npz` no longer exists in `src/`.
2. **Missing random seeds:** [train.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/train.py) sets `SEED = 42`, but [train_cnn_lstm.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/train_cnn_lstm.py) and [train_cnn_lstm_delta.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/train_cnn_lstm_delta.py) set **no seeds** (`random`, `np.random`, `tf.random`). Results cannot be reproduced.
3. **Checkpoint vs. reported metric mismatch:** [train_cnn_lstm_delta.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/train_cnn_lstm_delta.py#L172-L176) prints `best_epoch = argmin(val_loss) + 1` (epoch 3) alongside `max(val_accuracy)` (13.75% at epochs 4/5/7/13), mixing metrics from different epochs.
4. **Incomplete delta evaluation:** [train_cnn_lstm_delta.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/train_cnn_lstm_delta.py) never evaluates the test set and outputs no classification report or confusion matrix.
5. **BN / ReLU ordering inconsistency:** [model.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/model.py) places `BatchNormalization` *before* `ReLU`; [model_cnn_lstm.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/model_cnn_lstm.py) and [model_cnn_lstm_delta.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/model_cnn_lstm_delta.py) place `ReLU` *before* `BatchNormalization`.
6. **Hardcoded / fragile paths and shapes:** [train.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/train.py) uses relative strings (fails outside project root); [train_cnn_lstm_delta.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/train_cnn_lstm_delta.py) hardcodes `(40, 228, 3)` and `num_classes=8`, loads splits from a redundant file (`delta_dataset_splits.npz`), and passes `allow_pickle=True` unnecessarily.
7. **Mid-file import:** [train_cnn_lstm.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/train_cnn_lstm.py#L114) executes `import pandas as pd` near the bottom of the script.
8. **Weighted training loss vs. unweighted validation loss:** `model.fit(..., class_weight=class_weights)` optimizes a class-weighted objective, whereas `validation_data=(X_val, y_val)` logs **unweighted** `val_loss` (minor objective mismatch; macro-F1 / UAR should also be tracked).
9. **Blocking visualization:** [evaluate_validation.py](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/src/evaluate_validation.py#L78) calls `plt.show()`, blocking execution in automated/headless environments.

---

## 4. Audit of Saved Training Histories & Model Evaluations

### 4.1 Model 1: CNN ([training_history.csv](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/results/training_history.csv), 13 epochs)
- **Params:** `102,344` total (`101,896` trainable, `448` non-trainable).
- **Curve summary:**
  - Epoch 1 (saved checkpoint): `train_loss=2.0683`, `train_acc=13.85%`, **`val_loss=2.0491`**, `val_acc=15.83%`.
  - Epoch 5 (peak `val_acc`): `train_loss=1.8278`, `train_acc=28.96%`, `val_loss=2.3489`, `val_acc=16.67%`.
  - Epoch 13 (stopped): `train_loss=1.5671`, `train_acc=43.65%`, `val_loss=2.5276`, `val_acc=12.92%` (**30.73 pp train–val gap**).
- **Saved model prediction behavior (Val):** predicts only 4 of 8 classes (`happy: 137`, `angry: 52`, `fearful: 44`, `surprised: 7`); mean max confidence `0.1455`; `macro_f1 = 0.0893` (Test `macro_f1 = 0.0533`).
- **Diagnosis:** `val_loss` diverged monotonically from epoch 2 onward — classic immediate overfitting caused by `GlobalAveragePooling2D` erasing frequency-band identity and averaging ~65% silence/padding into a speaker-biased vector.

### 4.2 Model 2: CNN-LSTM ([cnn_lstm_training_history.csv](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/results/cnn_lstm_training_history.csv), 59 epochs)
- **Params:** `442,568` total (`442,120` trainable; **`344,320` = 77.8% in `LSTM(64)` alone**).
- **Curve summary:**
  - Epochs 1–12: flat plateau at `val_acc = 12.08–13.33%`, `val_loss = 2.066–2.093` (random chance $\ln(8) = 2.0794$).
  - Epoch 48 (peak `val_acc`): `train_loss=1.2182`, `train_acc=54.37%`, `val_loss=1.6095`, **`val_acc=38.33%`**.
  - Epoch 49 (**saved checkpoint**): `train_loss=1.2091`, `train_acc=54.79%`, **`val_loss=1.5790`**, `val_acc=36.67%` (gap: **18.12 pp**).
  - Epoch 59 (stopped): `train_loss=1.0713`, `train_acc=63.13%`, `val_loss=1.6259`, `val_acc=37.50%` (gap: **25.63 pp**).
- **Validation per-class report & [confusion matrix](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/results/cnn_lstm_validation_confusion_matrix.png):**

| Emotion | Support | Predicted Count | Precision | Recall | F1-Score | Dominant Error Pattern |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `neutral` | 16 | 22 | 0.36 | 0.50 | 0.42 | 8/16 confused with `calm` |
| `calm` | 32 | 41 | 0.56 | 0.72 | 0.63 | 6/32 confused with `neutral` |
| `happy` | 32 | 47 | 0.38 | 0.56 | 0.46 | 6/32 → `angry`, 3/32 → `fearful` |
| `sad` | 32 | **10** | 0.20 | **0.06** | **0.10** | Scattered: 9→`fearful`, 7→`disgust`, 6→`calm`, 4→`neutral` |
| `angry` | 32 | **71** | 0.32 | 0.72 | 0.45 | Over-predicted: absorbs 17 `disgust`, 13 `surprised`, 10 `fearful` |
| `fearful` | 32 | 20 | 0.10 | **0.06** | **0.08** | 16/32 → `happy`, 10/32 → `angry` |
| `disgust` | 32 | 22 | 0.41 | 0.28 | 0.33 | 17/32 → `angry` |
| `surprised` | 32 | **7** | 0.43 | **0.09** | **0.15** | 13/32 → `angry`, 5→`happy`, 5→`disgust` |
| **Overall** | 240 | 240 | macro 0.35 | macro 0.38 | **macro 0.33** | Acc: **36.67%** (mean max conf: `0.4028`) |

- **Test set (existing baseline read-only check):** `test_loss = 1.6586`, `test_acc = 34.58%`, **`test_macro_f1 = 0.2495`** (nearly **10 pp below accuracy** — severe per-class imbalance in predictions).
- **Interpretation:** The model separates **low-arousal** (`neutral`/`calm`) from **high-arousal** (`angry`/`happy`) moderately well, but lacks the prosodic, pitch, and clean temporal cues needed to distinguish valence or intensity (`fearful` vs `happy`, `disgust`/`surprised` vs `angry`, `sad` vs low-energy classes).

### 4.3 Model 3: Delta CNN-LSTM ([cnn_lstm_delta_training_history.csv](file:///c:/Users/LENOVO/Speech_Emotion_Recognition/results/cnn_lstm_delta_training_history.csv), 13 epochs)
- **Params:** `443,144` total (`442,696` trainable; **`344,320` = 77.7% in `LSTM(64)`**).
- **Curve summary:**
  - All 13 epochs stayed at `val_acc ≤ 13.75%` and `val_loss ≈ 2.075–2.091`.
  - Epoch 3 (**saved checkpoint**): `val_loss=2.0749`, `val_acc=13.33%`, `macro_f1=0.0294`.
  - Training stopped at epoch 13 (`EarlyStopping(patience=10)` anchored to epoch 3).
- **Saved model prediction behavior (Val):** predicts **`disgust` for 240/240 samples (100% collapse)**. Class probability means lie in `[0.1136, 0.1359]` with standard deviation **`0.0003 – 0.0016`** across all 240 files!

---

## 5. Why the Models Are Underperforming (Root-Cause Synthesis)

1. **Why Delta CNN-LSTM collapsed completely (13.33% saved / 13.75% peak):**
   - Just like the original CNN-LSTM, unmasked `LSTM(64, return_sequences=False)` after ~26 silence/zero timesteps creates a **severe vanishing-gradient saddle plateau** during early epochs.
   - The original CNN-LSTM happened to escape that plateau at epoch 13–14; the delta run had its `val_loss` dip slightly (`2.091 → 2.0749`) at epoch 3 by shifting output biases slightly away from `neutral` (matching the 1:2 class ratio), which anchored `EarlyStopping(patience=10)` and **terminated training at epoch 13 — right before symmetry could break**.
   - Extreme onset/offset spikes in `delta` (`-10.23σ` to `+9.53σ`) and `delta_delta` (`-11.88σ` to `+10.21σ`), combined with no gradient clipping, no seed control, and `ReLU → BatchNorm` ordering, made escaping that saddle even harder.
2. **Why CNN-LSTM plateaus around ~35–38% accuracy (0.25–0.33 macro-F1):**
   - ~65% of the tensor is silence or zero-padding, and the LSTM's final hidden state forgets earlier speech cues over ~26 trailing non-speech frames.
   - `442K` parameters with `77.8%` concentrated in one `LSTM(64)` layer (receiving `1,280`-dim flattened vectors per step) massively over-parameterizes a `960`-clip, `16`-speaker dataset — driving the 18–26 pp train–val gap.
   - **No data augmentation** → overfitting to 16 speaker voices and 2 fixed sentences.
   - **No prosody & DCT decorrelation penalty:** 40 MFCCs decorrelate neighboring bins (weakening 2D Conv `(3,3)` spatial inductive bias), retain noisy high-order cepstral coefficients (20–39), and omit explicit pitch/F0, energy contour, and spectral cues needed to separate `sad`, `fearful`, `disgust`, and `surprised`.
3. **Why CNN immediately overfit from epoch 2:**
   - `GlobalAveragePooling2D` destroys both frequency-axis identity (mixing MFCC 0 energy with MFCC 39 noise) and temporal evolution, averaging speech with ~65% silence/padding. The resulting global summary vector memorizes speaker timbre on the 16 training actors.

*(Note: In general, higher training accuracy on 960 clips from 16 speakers is **evidence of overfitting**, not better generalization — as clearly seen in CNN epoch 13: 43.65% train vs. 12.92% val.)*

---

## 6. Prioritized Recommendations

Preserve the **independent test split (Actors 21–24)** completely locked throughout all iterations below. Evaluate all design choices on **Validation (Actors 17–20)** or, even better, **speaker-grouped cross-validation over Actors 1–20**.

### Priority 0 — Critical Fixes (Data Pipeline & Reproducibility)
1. **Trim leading/trailing silence before feature extraction** (`librosa.effects.trim`, e.g., tuned `top_db` verified visually on waveforms across `sad`/`calm`/`neutral` so quiet speech isn't clipped). *Why:* Eliminates ~50% non-speech frames per file, lowers padding overhead, prevents silence from distorting `delta`/`delta_delta` `std`, and removes trailing silence from LSTM/pooling steps.
2. **Replace raw right-zero-padding with proper sequence handling (or fixed-duration crop/pad after trimming + masking).** Use a `Masking` / boolean length mask passed to RNNs and **masked temporal pooling / attention pooling** instead of reading the final hidden state of a zero-padded sequence. *Why:* Guarantees padded timesteps contribute zero gradient/activation corruption and prevents forgetting actual speech.
3. **Unify pipeline scripts, set deterministic seeds, and lock the test split.** Consolidate dataset building into one reproducible config-driven script (fixing the lost 1-ch MFCC builder), set `random`, `numpy`, and `tf.random` seeds in every trainer, use `Path(__file__).resolve().parent.parent` everywhere, remove `allow_pickle=True`, and move test evaluation into a standalone script run *only* after model selection. *Why:* Makes every ablation scientifically comparable and prevents indirect test leakage.
4. **Fix evaluation reporting & checkpoint alignment.** Always log and report **accuracy, macro-F1 (UAR), weighted-F1, balanced accuracy, per-class precision/recall/F1, and confusion matrices** *from the saved checkpoint itself* (never mix `argmin(val_loss)` epoch with `max(val_acc)`). Remove blocking `plt.show()` calls. *Why:* Accuracy alone hides class collapse (`34.58%` acc vs. `0.2495` macro-F1 on the current test set!).

### Priority 1 — High-Impact Representation & Feature Improvements
5. **Switch from 40 MFCCs to Log-Mel Spectrograms (64 or 128 mel bins) + prosodic features (or lower-order MFCC 13–20 + F0/energy).** Compute at consistent frame rate (`n_fft=1024`, `hop_length=256` or `512` at 16–22.05 kHz). *Why:* Adjacent mel bins represent adjacent frequencies, giving 2D convolutions true local harmonic/formant inductive bias; Log-Mel preserves pitch harmonics and intensity cues that DCT/MFCCs discard. Adding utterance-level or frame-level **F0 (pitch), RMS energy, zero-crossing rate, and spectral centroid/contrast** directly helps separate `sad`/`calm`/`neutral` and `angry`/`fearful`/`happy`/`surprised`.
6. **Handle loudness normalization thoughtfully & fix delta scaling.** Test utterance-level peak/RMS normalization *while keeping raw RMS/energy summary features* if needed, and compute `delta`/`delta_delta` **only after silence trimming**. Clip extreme outliers or apply robust scaling (e.g., median/IQR or `tanh`/winsorization) rather than blindly z-scoring across silence. *Why:* Removes the 112× RMS variance and ±11.88σ delta spikes without losing loudness cues that distinguish arousal.
7. **Add utterance-level Cepstral/Feature Mean-Variance Normalization (CMVN) as an ablation.** Compare global train-set normalization vs. per-utterance normalization (or hybrid). *Why:* Reduces speaker-channel/microphone shifts (like the `-0.1139` test mean shift) on unseen actors.

### Priority 2 — Architecture & Regularization Upgrades
8. **Reduce parameter concentration and fix sequence pooling.** Before passing CNN features to an RNN, apply **frequency-axis pooling** (e.g., `MaxPool2D((2,2))` + `Conv` stride or frequency-mean pooling) so the RNN receives a compact sequence (e.g., `64–128` dims instead of `1,280`), use **Bidirectional GRU/LSTM** with **masked attention pooling or mean+std statistics pooling**, and place `BatchNormalization` consistently *before* `ReLU` (or try `LayerNormalization` for variable-length sequences). *Why:* Cuts overfitting risk and removes the single-direction trailing-timestep bottleneck.
9. **Add targeted speech data augmentation (training split only!).** Implement on-the-fly **SpecAugment** (time/frequency masking), mild **additive Gaussian noise**, **time shifting**, **gain perturbation**, and **small pitch/speed shifts**. *Why:* Expands effective diversity beyond 960 clips / 16 actors / 2 sentences — critical for speaker-independent generalization.
10. **Add proper regularization & optimization hygiene.** Use **AdamW** (weight decay `1e-4`–`1e-2`), **gradient clipping** (`global_clipnorm=1.0`), **label smoothing** (`0.05–0.1`), **spatial dropout** in Conv blocks, **recurrent dropout** (or dropout between layers), and a **warmup + cosine decay** or gentler `ReduceLROnPlateau` schedule. Give `EarlyStopping` a short warm grace period (`start_from_epoch`) or track smoothed `val_macro_f1` / `val_loss` so models don't prematurely stop on epoch-3 bias shifts.

### Priority 3 — Validation Strategy & Experimental Discipline
11. **Adopt Speaker-Grouped K-Fold CV on Actors 1–20 (keeping Actors 21–24 locked).** Use e.g. 5-fold `GroupKFold(groups=actors)` (4 actors = 2M/2F per fold) so model/hyperparameter decisions average across **all 20 dev actors** instead of 4. Report mean ± std across folds before running one final evaluation on locked Actors 21–24. *Why:* Dramatically lowers variance during tuning without sacrificing the independent test split.
12. **Start with a fast classical/statistical baseline.** Train an **SVM (RBF)** or **Logistic Regression** on aggregated utterance statistics (mean, std, percentiles of MFCC/delta/Log-Mel/F0/RMS/ZCR) using `StandardScaler` fit on train only. *Why:* Gives a strong, leak-free, low-variance speaker-independent reference point in seconds and verifies whether feature extraction carries discriminative emotion signal before scaling deep architectures.
13. **Check 6-class / 7-class vs. 8-class diagnostics (optional analysis only).** Keep 8-class RAVDESS as the main benchmark, but inspect `neutral + calm` confusion separately in error analysis since `neutral` has half the support and only `normal` intensity.

---

## 7. Additional Architectures & Pretrained Speech Models Worth Testing

> **Note on current environment:** Only **TensorFlow/Keras** is installed. Pretrained Hugging Face speech transformers typically require installing `torch`, `torchaudio`, and `transformers` (or using a separate environment). Also consider GPU availability (e.g., Colab/Kaggle GPU) if fine-tuning large speech transformers.

### A. Strong From-Scratch Models (TensorFlow/Keras — No Extra Framework Needed)
| Architecture | Why It Fits This Task |
| :--- | :--- |
| **Classical Baseline: RBF-SVM / Logistic Regression on OpenSMILE-like/Librosa stats** | Very low variance on 960 clips; strong sanity check that prosodic + spectral features separate emotions across speakers. |
| **2D CNN + Frequency-Preserving Pooling + Attention Pooling (Log-Mel)** | Fixes `GlobalAveragePooling2D` weakness by preserving frequency/band cues and weighting active speech frames via learned attention instead of silence. |
| **CRNN (CNN + BiGRU + Masked Attention Pooling)** | BiGRU has fewer parameters than LSTM (easier to regularize on 960 clips) and captures prosodic contours from *both* forward and backward directions with masked attention over valid speech. |
| **1D Dilated CNN / ResNet-SE (Squeeze-and-Excitation) on Mel + Prosody** | Residual connections eliminate flat saddle plateaus; SE blocks reweight informative frequency channels; fast and stable without recurrent vanishing gradients. |
| **Multi-Branch Fusion Model** | Branch 1: 2D CNN/CRNN on Log-Mel spectrogram (temporal-spectral patterns). Branch 2: MLP on utterance-level prosodic stats (F0 mean/std/range, energy, duration, spectral contrast). Directly targets `sad`/`fearful`/`disgust`/`surprised` confusions. |

### B. Pretrained Speech & Audio Foundation Models (Highest Generalization Potential on Small SER Datasets)
Training deep models from scratch on **960 clips from 16 speakers** is inherently data-starved. Pretrained self-supervised speech models learn rich speaker-invariant prosody, intonation, and acoustic representations from tens of thousands of hours of speech — making them especially strong candidates for speaker-independent RAVDESS:

| Pretrained Model | Key Properties | Recommended Strategy |
| :--- | :--- | :--- |
| **`microsoft/wavlm-base-plus`** | Trained on 94k hrs (including overlapping/noisy speech); excels at paralinguistic & prosodic tasks including SER. | Resample RAVDESS to **16 kHz** (raw 48 kHz available!). Start with **frozen encoder + weighted layer sum + attentive statistics pooling + linear/MLP head** (very fast, low overfitting), then optionally unfreeze top layers with low LR (`1e-5`–`5e-5`). |
| **`facebook/hubert-base-ls960` / `superb/hubert-large-superb-er`** | Self-supervised speech representations; SUPERB-ER variants are already benchmarked on emotion recognition. | Frozen feature extraction / layer-weighted pooling first; compare fairly on the exact same Actors 1–20 CV and locked Actors 21–24 test split. *(Note: do not use a model already fine-tuned on RAVDESS for honest evaluation!)* |
| **`facebook/wav2vec2-base` / `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition` *(avoid if trained on RAVDESS!)*** | Strong acoustic-prosodic features; **verify pretraining data carefully** to ensure zero overlap with RAVDESS Actors 21–24. | Prefer **self-supervised base checkpoints** (`wavlm-base-plus`, `hubert-base-ls960`, `wav2vec2-base`) fine-tuned strictly on your training split so the test split remains genuinely unseen. |
| **YAMNet / VGGish (TensorFlow Hub)** | TensorFlow-native pretrained audio embeddings (16 kHz). | Easy drop-in baseline inside the existing TF environment, though general audio (AudioSet) embeddings are typically less specialized for speech prosody than WavLM/HuBERT. |
| **Whisper Encoder (`openai/whisper-small` / `whisper-base`)** | Robust multilingual speech encoder (16 kHz, 80-bin log-mel). | Frozen encoder representations + attentive pooling head; captures linguistic + paralinguistic context well. |

> **Important Leakage Warning for Pretrained Models:** Always verify the model card of any emotion-fine-tuned checkpoint before testing it. Public SER checkpoints on Hugging Face are sometimes trained on **RAVDESS itself** — evaluating such a checkpoint on Actors 21–24 would invalidate the independent test split. Use **self-supervised base models** (pretrained without emotion labels or RAVDESS) and train your classifier strictly on your own training split.

---

## 8. Suggested Staged Execution Plan (Pending Approval)

1. **Stage 1 — Clean Foundation:** Refactor pipeline (silence trim, 16 kHz/22.05 kHz config, unified reproducible scripts, deterministic seeds, speaker-grouped CV on Actors 1–20, locked Test Actors 21–24, unified evaluation reporting macro-F1/UAR + confusion matrix).
2. **Stage 2 — Fast Baselines:** Statistical RBF-SVM baseline + fixed CNN/CRNN with Log-Mel + masking + attention pooling + SpecAugment.
3. **Stage 3 — Controlled Ablations:** Compare MFCC vs. MFCC+delta (fixed scaling) vs. Log-Mel vs. Log-Mel+prosody; compare pooling & regularization choices using CV mean ± std.
4. **Stage 4 — Pretrained Speech Model Comparison:** Benchmark a self-supervised pretrained speech encoder (e.g., `wavlm-base-plus` or `hubert-base-ls960`) on the exact same CV folds.
5. **Stage 5 — Final Locked Test Evaluation & Documentation:** Run the single best CV-selected model (and compare against baseline) **once** on the untouched Test split (Actors 21–24), save confusion matrices/reports, and only then proceed to inference/frontend work.


---

*Awaiting your approval before making any code changes, installing packages, or starting training.*
