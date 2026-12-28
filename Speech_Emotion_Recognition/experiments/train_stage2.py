"""Stage 2: Train, compare, select (on val ONLY), and evaluate winning model ONCE on locked test.

Models:
  1. RBF-SVM on valid-frame MFCC-20 + delta + delta-delta statistics
  2. Masked Log-Mel CNN
  3. Masked Log-Mel CNN-BiGRU with Attention

Preserves all existing files in src/, models/, dataset/processed/, and results/.
Saves new artifacts under experiments/stage2/ and copies the winning model into models/stage2_best_*.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Dict, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight

from experiments.config import DEFAULT_CONFIG, EMOTION_LABELS, ExperimentConfig, get_paths
from experiments.data_loader import load_dev_data, load_locked_test_data, load_norm_stats
from experiments.models_stage2 import (
    build_cnn_bigru_attention,
    build_logmel_cnn,
    check_mask_invariance,
)
from experiments.utils import save_json, set_global_seed


def compute_valid_frame_mfcc_stats(X: np.ndarray, frame_lengths: np.ndarray) -> np.ndarray:
    """Extract per-coeff, per-channel [mean, std, p10, p50, p90] over valid frames ONLY."""
    n, n_coeff, _, n_ch = X.shape
    n_stats = 5
    out = np.zeros((n, n_coeff * n_ch * n_stats), dtype=np.float32)

    for i in range(n):
        valid = int(frame_lengths[i])
        seg = X[i, :, :valid, :]  # (n_coeff, valid, n_ch)
        mean = np.mean(seg, axis=1)
        std = np.std(seg, axis=1)
        p10 = np.percentile(seg, 10, axis=1)
        p50 = np.percentile(seg, 50, axis=1)
        p90 = np.percentile(seg, 90, axis=1)
        out[i] = np.concatenate([mean, std, p10, p50, p90], axis=0).reshape(-1)

    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite values detected in MFCC statistical features!")
    return out


def _plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, title: str, output_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(EMOTION_LABELS)))
    plt.figure(figsize=(9, 7.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=EMOTION_LABELS,
        yticklabels=EMOTION_LABELS,
    )
    plt.xlabel("Predicted Emotion")
    plt.ylabel("Actual Emotion")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _plot_training_curves(history_dict: dict, title: str, output_path: Path) -> None:
    epochs = np.arange(1, len(history_dict["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    axes[0].plot(epochs, history_dict["loss"], label="Train loss", linewidth=1.8)
    axes[0].plot(epochs, history_dict["val_loss"], label="Val loss", linewidth=1.8)
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, np.array(history_dict["accuracy"]) * 100.0, label="Train acc (%)", linewidth=1.8)
    axes[1].plot(epochs, np.array(history_dict["val_accuracy"]) * 100.0, label="Val acc (%)", linewidth=1.8)
    axes[1].set_title(f"{title} — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(EMOTION_LABELS)),
        target_names=list(EMOTION_LABELS),
        output_dict=True,
        zero_division=0,
    )
    per_class_recall = {emo: round(float(report_dict[emo]["recall"]), 4) for emo in EMOTION_LABELS}
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "per_class_recall": per_class_recall,
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=np.arange(len(EMOTION_LABELS)),
            target_names=list(EMOTION_LABELS),
            zero_division=0,
        ),
    }


def _train_svm(cfg: ExperimentConfig, out_dir: Path) -> Tuple[dict, Path]:
    print("\n" + "=" * 60)
    print("MODEL 1: RBF-SVM Baseline (MFCC-20 + delta + delta-delta stats)")
    print("=" * 60)
    t0 = time.perf_counter()

    dev = load_dev_data("mfcc20_delta", cfg)
    train_idx = dev["train_idx"]
    val_idx = dev["val_idx"]

    X_tr_raw, fl_tr, y_tr = dev["X"][train_idx], dev["frame_lengths"][train_idx], dev["y"][train_idx]
    X_va_raw, fl_va, y_va = dev["X"][val_idx], dev["frame_lengths"][val_idx], dev["y"][val_idx]

    # Verify stats mask invariance on 8 samples
    X_alt = X_va_raw[:8].copy()
    for i in range(8):
        v = int(fl_va[i])
        X_alt[i, :, v:, :] = 999.0
    s1 = compute_valid_frame_mfcc_stats(X_va_raw[:8], fl_va[:8])
    s2 = compute_valid_frame_mfcc_stats(X_alt, fl_va[:8])
    svm_mask_diff = float(np.max(np.abs(s1 - s2)))
    assert svm_mask_diff == 0.0, f"SVM stats leaked padded values: {svm_mask_diff}"

    X_tr = compute_valid_frame_mfcc_stats(X_tr_raw, fl_tr)
    X_va = compute_valid_frame_mfcc_stats(X_va_raw, fl_va)
    print(f"Feature matrix: train={X_tr.shape}, val={X_va.shape} (mask invariance max diff = {svm_mask_diff:.2e})")

    # Small, sensible grid strictly on train -> val
    grid_results = []
    best_key = (-1.0, -1.0)
    best_params = None

    for cw in (None, "balanced"):
        for c_val in (0.5, 1.0, 2.0, 5.0, 10.0):
            for gamma in ("scale", 0.001, 0.003, 0.01):
                pipe = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("svc", SVC(kernel="rbf", C=c_val, gamma=gamma, class_weight=cw, random_state=cfg.seed)),
                    ]
                )
                pipe.fit(X_tr, y_tr)
                preds = pipe.predict(X_va)
                mf1 = float(f1_score(y_va, preds, average="macro", zero_division=0))
                acc = float(accuracy_score(y_va, preds))
                grid_results.append(
                    {"C": c_val, "gamma": str(gamma), "class_weight": str(cw), "val_macro_f1": mf1, "val_acc": acc}
                )
                if (mf1, acc) > best_key:
                    best_key = (mf1, acc)
                    best_params = {"C": c_val, "gamma": gamma, "class_weight": cw}

    pd.DataFrame(grid_results).sort_values(["val_macro_f1", "val_acc"], ascending=False).to_csv(
        out_dir / "svm_grid_results.csv", index=False
    )

    # Refit winning config with probability=True for calibrated confidences
    best_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svc",
                SVC(
                    kernel="rbf",
                    C=best_params["C"],
                    gamma=best_params["gamma"],
                    class_weight=best_params["class_weight"],
                    probability=True,
                    random_state=cfg.seed,
                ),
            ),
        ]
    )
    best_pipe.fit(X_tr, y_tr)
    val_preds = best_pipe.predict(X_va)
    tr_preds = best_pipe.predict(X_tr)

    val_metrics = _compute_metrics(y_va, val_preds)
    tr_acc = float(accuracy_score(y_tr, tr_preds))
    elapsed = time.perf_counter() - t0

    model_path = out_dir / "rbf_svm.joblib"
    joblib.dump({"pipeline": best_pipe, "best_params": best_params, "feature_set": "mfcc20_delta"}, model_path)

    _plot_confusion_matrix(
        y_va,
        val_preds,
        f"RBF-SVM Validation Confusion Matrix (Acc={val_metrics['accuracy']*100:.2f}%, F1={val_metrics['macro_f1']:.3f})",
        out_dir / "svm_val_confusion_matrix.png",
    )
    (out_dir / "svm_val_report.txt").write_text(val_metrics["classification_report"], encoding="utf-8")

    print(f"Best SVM params: {best_params}")
    print(
        f"SVM | train_acc={tr_acc*100:.2f}% | val_acc={val_metrics['accuracy']*100:.2f}% | "
        f"val_macro_f1={val_metrics['macro_f1']:.4f} | time={elapsed:.1f}s"
    )

    result = {
        "model_key": "rbf_svm",
        "model_name": "RBF-SVM (MFCC-20+Δ+ΔΔ stats)",
        "feature_set": "mfcc20_delta",
        "params_count": int(best_pipe.named_steps["svc"].n_support_.sum()),
        "best_hyperparams": {k: (str(v) if k in ("gamma", "class_weight") else v) for k, v in best_params.items()},
        "train_acc": round(tr_acc, 4),
        "val_metrics": val_metrics,
        "mask_invariance_max_diff": svm_mask_diff,
        "train_time_sec": round(elapsed, 2),
        "model_path": str(model_path),
    }
    return result, model_path


def _train_dl_model(
    model_key: str,
    model_name: str,
    builder_fn,
    cfg: ExperimentConfig,
    out_dir: Path,
    epochs: int = 75,
    batch_size: int = 32,
    lr: float = 1e-3,
) -> Tuple[dict, Path]:
    print("\n" + "=" * 60)
    print(f"DEEP MODEL: {model_name}")
    print("=" * 60)
    set_global_seed(cfg.seed, configure_tf=True)
    keras.backend.clear_session()
    t0 = time.perf_counter()

    dev = load_dev_data("log_mel_64", cfg)
    train_idx = dev["train_idx"]
    val_idx = dev["val_idx"]

    X_tr, m_tr, y_tr = dev["X"][train_idx], dev["mask"][train_idx], dev["y"][train_idx].astype(np.int32)
    X_va, m_va, y_va = dev["X"][val_idx], dev["mask"][val_idx], dev["y"][val_idx].astype(np.int32)

    # Justified balanced class weights (neutral=64 vs all others=128)
    classes = np.unique(y_tr)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_tr)
    class_weights = {int(c): float(w) for c, w in zip(classes, weights)}

    n_mels, max_frames = int(X_tr.shape[1]), int(X_tr.shape[2])
    model = builder_fn(n_mels=n_mels, max_frames=max_frames, num_classes=len(EMOTION_LABELS))
    total_params = int(model.count_params())
    print(f"Built {model.name}: input={X_tr.shape[1:]}, mask={m_tr.shape[1:]}, params={total_params:,}")

    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4, global_clipnorm=1.0),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    ckpt_path = out_dir / f"{model_key}.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=0,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=11,
            start_from_epoch=10,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=4,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    history = model.fit(
        [X_tr, m_tr],
        y_tr,
        validation_data=([X_va, m_va], y_va),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        shuffle=True,
        verbose=2,
    )

    hist_df = pd.DataFrame(history.history)
    hist_df.to_csv(out_dir / f"{model_key}_history.csv", index=False)
    _plot_training_curves(history.history, model_name, out_dir / f"{model_key}_curves.png")

    # Reload from disk to verify custom-layer serialization works cleanly
    best_model = keras.models.load_model(ckpt_path)

    # Mask-invariance verification on validation batch
    mask_diff = check_mask_invariance(best_model, X_va[:16], m_va[:16])
    print(f"Mask invariance check (max |p - p_corrupted_pad|): {mask_diff:.2e}")
    assert mask_diff < 1e-5, f"{model_key}: Padded frames leaked into predictions! diff={mask_diff}"

    val_loss, val_acc_keras = best_model.evaluate([X_va, m_va], y_va, verbose=0)
    val_probs = best_model.predict([X_va, m_va], verbose=0)
    val_preds = np.argmax(val_probs, axis=1)
    tr_loss, tr_acc = best_model.evaluate([X_tr, m_tr], y_tr, verbose=0)

    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    val_metrics = _compute_metrics(y_va, val_preds)
    elapsed = time.perf_counter() - t0

    _plot_confusion_matrix(
        y_va,
        val_preds,
        f"{model_name} Validation CM (Acc={val_metrics['accuracy']*100:.2f}%, F1={val_metrics['macro_f1']:.3f})",
        out_dir / f"{model_key}_val_confusion_matrix.png",
    )
    (out_dir / f"{model_key}_val_report.txt").write_text(val_metrics["classification_report"], encoding="utf-8")

    print(
        f"{model_name} | best_ep={best_epoch}/{len(hist_df)} | train_acc={tr_acc*100:.2f}% | "
        f"val_loss={val_loss:.4f} | val_acc={val_metrics['accuracy']*100:.2f}% | "
        f"val_macro_f1={val_metrics['macro_f1']:.4f} | time={elapsed:.1f}s"
    )

    result = {
        "model_key": model_key,
        "model_name": model_name,
        "feature_set": "log_mel_64",
        "params_count": total_params,
        "best_epoch": best_epoch,
        "epochs_ran": int(len(hist_df)),
        "train_loss": round(float(tr_loss), 4),
        "train_acc": round(float(tr_acc), 4),
        "val_loss": round(float(val_loss), 4),
        "class_weight": "balanced",
        "val_metrics": val_metrics,
        "mask_invariance_max_diff": mask_diff,
        "train_time_sec": round(elapsed, 2),
        "model_path": str(ckpt_path),
    }
    return result, ckpt_path


def run_stage2(cfg: ExperimentConfig = DEFAULT_CONFIG) -> dict:
    set_global_seed(cfg.seed, configure_tf=True)
    paths = get_paths(cfg)
    out_dir = paths["experiments_dir"] / "stage2"
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = paths["project_root"] / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Train & validate all 3 models (test set strictly LOCKED)
    svm_res, svm_path = _train_svm(cfg, out_dir)
    cnn_res, cnn_path = _train_dl_model(
        model_key="logmel_cnn",
        model_name="Log-Mel CNN (Masked)",
        builder_fn=build_logmel_cnn,
        cfg=cfg,
        out_dir=out_dir,
        epochs=55,
        batch_size=32,
        lr=1.5e-3,
    )
    bigru_res, bigru_path = _train_dl_model(
        model_key="cnn_bigru_attn",
        model_name="CNN-BiGRU + Attention (Masked)",
        builder_fn=build_cnn_bigru_attention,
        cfg=cfg,
        out_dir=out_dir,
        epochs=55,
        batch_size=32,
        lr=1.5e-3,
    )

    all_results = [svm_res, cnn_res, bigru_res]

    # 2. Save comparison CSV (validation metrics ONLY for selection)
    comp_rows = []
    for r in all_results:
        vm = r["val_metrics"]
        row = {
            "model_key": r["model_key"],
            "model_name": r["model_name"],
            "feature_set": r["feature_set"],
            "params_or_sv": r["params_count"],
            "train_acc": r["train_acc"],
            "val_acc": vm["accuracy"],
            "val_balanced_acc": vm["balanced_accuracy"],
            "val_macro_f1": vm["macro_f1"],
            "val_weighted_f1": vm["weighted_f1"],
            "mask_invariance_max_diff": r["mask_invariance_max_diff"],
            "train_time_sec": r["train_time_sec"],
        }
        for emo in EMOTION_LABELS:
            row[f"val_recall_{emo}"] = vm["per_class_recall"][emo]
        comp_rows.append(row)

    comp_df = pd.DataFrame(comp_rows).sort_values(["val_macro_f1", "val_acc"], ascending=False)
    comp_csv = out_dir / "model_comparison.csv"
    comp_df.to_csv(comp_csv, index=False)

    # 3. Select best model strictly on validation (macro-F1, tie-break accuracy)
    best_key = str(comp_df.iloc[0]["model_key"])
    best_res = next(r for r in all_results if r["model_key"] == best_key)
    src_model_path = Path(best_res["model_path"])
    ext = src_model_path.suffix
    final_model_path = models_dir / f"stage2_best_{best_key}{ext}"
    shutil.copy2(src_model_path, final_model_path)

    # Save exact preprocessing config + norm stats pointer alongside winning model
    norm_stats = load_norm_stats(best_res["feature_set"], cfg)
    save_json(
        {
            "selected_model_key": best_key,
            "selected_model_name": best_res["model_name"],
            "saved_model_path": str(final_model_path),
            "feature_set": best_res["feature_set"],
            "norm_stats_file": f"experiments/data/norm_stats_{best_res['feature_set']}.npz",
            "config": cfg.to_dict(),
            "config_hash": cfg.config_hash(),
            "norm_feature_mean_shape": list(norm_stats["feature_mean"].shape),
            "norm_feature_std_shape": list(norm_stats["feature_std"].shape),
        },
        out_dir / "best_model_config.json",
    )

    print("\n" + "=" * 60)
    print(f"SELECTED BEST MODEL (VALIDATION): {best_res['model_name']}")
    print(
        f"  val_acc={best_res['val_metrics']['accuracy']*100:.2f}% | "
        f"val_macro_f1={best_res['val_metrics']['macro_f1']:.4f}"
    )
    print(f"  Copied to: {final_model_path}")
    print("=" * 60)

    # 4. ONE-TIME UNLOCKED EVALUATION ON ACTORS 21-24
    print("\n>>> Unlocking Actors 21-24 for SINGLE final test evaluation...")
    test_data = load_locked_test_data(best_res["feature_set"], unlock_for_final_eval=True, cfg=cfg)
    y_te = test_data["y"].astype(np.int32)

    if best_key == "rbf_svm":
        bundle = joblib.load(final_model_path)
        X_te_stats = compute_valid_frame_mfcc_stats(test_data["X"], test_data["frame_lengths"])
        test_preds = bundle["pipeline"].predict(X_te_stats)
        test_loss = None
    else:
        loaded_model = keras.models.load_model(final_model_path)
        X_te, m_te = test_data["X"], test_data["mask"]
        test_loss, _ = loaded_model.evaluate([X_te, m_te], y_te, verbose=0)
        test_probs = loaded_model.predict([X_te, m_te], verbose=0)
        test_preds = np.argmax(test_probs, axis=1)

    test_metrics = _compute_metrics(y_te, test_preds)
    if test_loss is not None:
        test_metrics["test_loss"] = round(float(test_loss), 4)

    _plot_confusion_matrix(
        y_te,
        test_preds,
        f"LOCKED TEST (Actors 21–24) — {best_res['model_name']} "
        f"(Acc={test_metrics['accuracy']*100:.2f}%, F1={test_metrics['macro_f1']:.3f})",
        out_dir / f"final_test_{best_key}_confusion_matrix.png",
    )
    (out_dir / f"final_test_{best_key}_report.txt").write_text(
        test_metrics["classification_report"], encoding="utf-8"
    )

    summary_json = {
        "config_hash": cfg.config_hash(),
        "selection_criterion": "val_macro_f1 (tie-break: val_acc)",
        "models": all_results,
        "selected_model_key": best_key,
        "selected_model_path": str(final_model_path),
        "final_test_evaluation": {
            "test_actors": list(cfg.test_actors),
            "n_test_samples": int(len(y_te)),
            "metrics": test_metrics,
        },
    }
    save_json(summary_json, out_dir / "metrics.json")

    print("\nFINAL TEST RESULTS (Actors 21-24 — SINGLE EVALUATION):")
    if test_loss is not None:
        print(f"  Test Loss:         {test_loss:.4f}")
    print(f"  Test Accuracy:     {test_metrics['accuracy']*100:.2f}%")
    print(f"  Test Balanced Acc: {test_metrics['balanced_accuracy']*100:.2f}%")
    print(f"  Test Macro-F1:     {test_metrics['macro_f1']:.4f}")
    print(f"  Test Weighted-F1:  {test_metrics['weighted_f1']:.4f}")
    print("\n" + test_metrics["classification_report"])
    print(f"Saved metrics JSON: {out_dir / 'metrics.json'}")
    print(f"Saved comparison:   {comp_csv}")
    return summary_json


if __name__ == "__main__":
    run_stage2()
