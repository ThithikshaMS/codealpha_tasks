"""Train-only (Actors 1-16) silence-trimming sweep and duration/energy audit.

Does NOT touch validation actors (17-20) or locked test actors (21-24).
Does NOT build feature datasets or train any model.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.audio_preprocess import load_audio, trim_silence_guarded
from experiments.config import DEFAULT_CONFIG, EMOTION_LABELS, ExperimentConfig, get_paths
from experiments.utils import list_ravdess_files, save_json, set_global_seed


def run_silence_trim_audit(cfg: ExperimentConfig = DEFAULT_CONFIG) -> dict:
    set_global_seed(cfg.seed)
    paths = get_paths(cfg)
    reports_dir = paths["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    # STRICTLY training actors only (1-16)
    records = list_ravdess_files(paths["raw_dataset_dir"], actors=cfg.train_actors)
    actors_seen = sorted({int(r["actor_id"]) for r in records})
    assert set(actors_seen).issubset(set(cfg.train_actors)), "Non-training actor leaked into audit!"
    assert set(actors_seen).isdisjoint(set(cfg.val_actors)), "Validation actor leaked into audit!"
    assert set(actors_seen).isdisjoint(set(cfg.test_actors)), "Test actor leaked into audit!"

    print(f"Loading {len(records)} training recordings (Actors {actors_seen[0]}-{actors_seen[-1]}) at {cfg.sample_rate} Hz...")
    loaded = []
    for rec in records:
        audio, _ = load_audio(rec["path"], cfg)
        loaded.append((rec, audio))

    raw_durations = np.array([len(a) / cfg.sample_rate for _, a in loaded], dtype=np.float64)
    print(
        f"Raw train duration (s): min={raw_durations.min():.3f}, p50={np.percentile(raw_durations, 50):.3f}, "
        f"p90={np.percentile(raw_durations, 90):.3f}, p95={np.percentile(raw_durations, 95):.3f}, "
        f"p99={np.percentile(raw_durations, 99):.3f}, max={raw_durations.max():.3f}"
    )

    detail_rows = []
    fallback_rows = []
    emotion_summary_rows = []
    overall_summaries = {}

    for top_db in cfg.trim_sweep_values:
        per_clip = []
        for rec, audio in loaded:
            _, info = trim_silence_guarded(audio, cfg, top_db=top_db)
            row = {
                "filename": rec["filename"],
                "actor_id": rec["actor_id"],
                "gender": rec["gender"],
                "emotion_id": rec["emotion_id"],
                "emotion": rec["emotion_name"],
                "intensity": rec["intensity"],
                "requested_top_db": info.requested_top_db,
                "applied_top_db": info.applied_top_db if info.applied_top_db is not None else "untrimmed",
                "raw_duration_sec": info.raw_duration_sec,
                "raw_rms": info.raw_rms,
                "candidate_duration_sec": info.candidate_duration_sec,
                "candidate_energy_loss_pct": info.candidate_energy_loss_pct,
                "final_duration_sec": info.final_duration_sec,
                "final_removed_pct": info.final_removed_pct,
                "final_energy_loss_pct": info.final_energy_loss_pct,
                "final_start_sec": info.final_start_sample / cfg.sample_rate,
                "final_end_sec": info.final_end_sample / cfg.sample_rate,
                "fallback_used": info.fallback_used,
                "fallback_reason": info.fallback_reason,
            }
            detail_rows.append(row)
            per_clip.append(row)
            if info.fallback_used:
                fallback_rows.append(row)

        df_t = pd.DataFrame(per_clip)
        durs = df_t["final_duration_sec"].to_numpy()
        cand_loss = df_t["candidate_energy_loss_pct"].to_numpy()
        final_loss = df_t["final_energy_loss_pct"].to_numpy()
        rem_pct = df_t["final_removed_pct"].to_numpy()
        n_fb = int(df_t["fallback_used"].sum())
        n_untrim = int((df_t["applied_top_db"] == "untrimmed").sum())

        # Compute frames at configured hop_length
        hop = cfg.hop_length
        sr = cfg.sample_rate
        def _to_frames(sec: float) -> int:
            return int(np.floor(sec * sr / hop)) + 1

        overall = {
            "top_db": float(top_db),
            "n_files": int(len(df_t)),
            "duration_min_sec": round(float(durs.min()), 3),
            "duration_p05_sec": round(float(np.percentile(durs, 5)), 3),
            "duration_p50_sec": round(float(np.percentile(durs, 50)), 3),
            "duration_mean_sec": round(float(durs.mean()), 3),
            "duration_p90_sec": round(float(np.percentile(durs, 90)), 3),
            "duration_p95_sec": round(float(np.percentile(durs, 95)), 3),
            "duration_p99_sec": round(float(np.percentile(durs, 99)), 3),
            "duration_max_sec": round(float(durs.max()), 3),
            "frames_p95": _to_frames(float(np.percentile(durs, 95))),
            "frames_p99": _to_frames(float(np.percentile(durs, 99))),
            "frames_max": _to_frames(float(durs.max())),
            "removed_pct_median": round(float(np.median(rem_pct)), 2),
            "removed_pct_mean": round(float(rem_pct.mean()), 2),
            "removed_pct_max": round(float(rem_pct.max()), 2),
            "candidate_energy_loss_median_pct": round(float(np.median(cand_loss)), 4),
            "candidate_energy_loss_p95_pct": round(float(np.percentile(cand_loss, 95)), 4),
            "candidate_energy_loss_max_pct": round(float(cand_loss.max()), 4),
            "final_energy_loss_median_pct": round(float(np.median(final_loss)), 4),
            "final_energy_loss_p95_pct": round(float(np.percentile(final_loss, 95)), 4),
            "final_energy_loss_max_pct": round(float(final_loss.max()), 4),
            "fallback_count": n_fb,
            "untrimmed_fallback_count": n_untrim,
            "candidate_over_5pct_count": int((cand_loss > cfg.max_energy_loss_pct).sum()),
            "candidate_under_min_dur_count": int((df_t["candidate_duration_sec"] < cfg.min_trimmed_sec).sum()),
        }
        overall_summaries[f"{int(top_db)}"] = overall

        for emotion in EMOTION_LABELS:
            df_e = df_t[df_t["emotion"] == emotion]
            ed = df_e["final_duration_sec"].to_numpy()
            el_c = df_e["candidate_energy_loss_pct"].to_numpy()
            el_f = df_e["final_energy_loss_pct"].to_numpy()
            er = df_e["final_removed_pct"].to_numpy()
            emotion_summary_rows.append(
                {
                    "top_db": float(top_db),
                    "emotion": emotion,
                    "n_files": int(len(df_e)),
                    "dur_min_sec": round(float(ed.min()), 3),
                    "dur_p05_sec": round(float(np.percentile(ed, 5)), 3),
                    "dur_p50_sec": round(float(np.percentile(ed, 50)), 3),
                    "dur_p95_sec": round(float(np.percentile(ed, 95)), 3),
                    "dur_p99_sec": round(float(np.percentile(ed, 99)), 3),
                    "dur_max_sec": round(float(ed.max()), 3),
                    "removed_median_pct": round(float(np.median(er)), 2),
                    "cand_energy_loss_p95_pct": round(float(np.percentile(el_c, 95)), 4),
                    "cand_energy_loss_max_pct": round(float(el_c.max()), 4),
                    "final_energy_loss_median_pct": round(float(np.median(el_f)), 4),
                    "final_energy_loss_max_pct": round(float(el_f.max()), 4),
                    "fallback_count": int(df_e["fallback_used"].sum()),
                }
            )

    df_all = pd.DataFrame(detail_rows)
    df_emotion = pd.DataFrame(emotion_summary_rows)
    df_fallbacks = pd.DataFrame(fallback_rows)

    audit_csv = reports_dir / "silence_trim_audit.csv"
    fallbacks_csv = reports_dir / "silence_trim_fallbacks.csv"
    summary_json = reports_dir / "silence_trim_summary.json"
    summary_png = reports_dir / "silence_trim_summary.png"
    waveforms_png = reports_dir / "waveforms_trim_audit.png"

    df_emotion.to_csv(audit_csv, index=False)
    df_fallbacks.to_csv(fallbacks_csv, index=False)

    payload = {
        "actors_audited": actors_seen,
        "n_recordings": len(loaded),
        "sample_rate": cfg.sample_rate,
        "collar_ms": cfg.trim_collar_ms,
        "min_trimmed_sec": cfg.min_trimmed_sec,
        "max_energy_loss_pct": cfg.max_energy_loss_pct,
        "raw_duration_stats_sec": {
            "min": round(float(raw_durations.min()), 3),
            "p05": round(float(np.percentile(raw_durations, 5)), 3),
            "p50": round(float(np.percentile(raw_durations, 50)), 3),
            "mean": round(float(raw_durations.mean()), 3),
            "p90": round(float(np.percentile(raw_durations, 90)), 3),
            "p95": round(float(np.percentile(raw_durations, 95)), 3),
            "p99": round(float(np.percentile(raw_durations, 99)), 3),
            "max": round(float(raw_durations.max()), 3),
        },
        "sweep_summaries": overall_summaries,
        "total_fallback_events_across_sweep": int(len(df_fallbacks)),
    }
    save_json(payload, summary_json)

    # Summary plots across top_db values
    _plot_audit_summary(df_all, df_emotion, overall_summaries, raw_durations, summary_png)
    # Waveform inspection plot: quietest clip per emotion at top_db=30 (plus showing 25/35/40 boundaries)
    _plot_quiet_waveforms(loaded, cfg, waveforms_png)

    print("\n=== TRAIN-ONLY SILENCE TRIMMING SWEEP SUMMARY ===")
    for k, s in overall_summaries.items():
        print(
            f"top_db={k:>2s} | dur[min={s['duration_min_sec']:.2f}, p50={s['duration_p50_sec']:.2f}, "
            f"p95={s['duration_p95_sec']:.2f}, p99={s['duration_p99_sec']:.2f}, max={s['duration_max_sec']:.2f}] s | "
            f"removed_med={s['removed_pct_median']:.1f}% | "
            f"E_loss[cand_p95={s['candidate_energy_loss_p95_pct']:.3f}%, cand_max={s['candidate_energy_loss_max_pct']:.3f}%, "
            f"final_max={s['final_energy_loss_max_pct']:.3f}%] | "
            f"fallbacks={s['fallback_count']} (untrimmed={s['untrimmed_fallback_count']})"
        )

    print(f"\nSaved audit CSV:      {audit_csv}")
    print(f"Saved fallbacks CSV:  {fallbacks_csv}")
    print(f"Saved summary JSON:   {summary_json}")
    print(f"Saved summary plot:   {summary_png}")
    print(f"Saved waveform plot:  {waveforms_png}")
    return payload


def _plot_audit_summary(
    df_all: pd.DataFrame,
    df_emotion: pd.DataFrame,
    overall_summaries: dict,
    raw_durations: np.ndarray,
    output_path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    sweep = sorted(df_all["requested_top_db"].unique())

    # 1. Trimmed duration distribution per top_db vs raw
    ax = axes[0, 0]
    ax.hist(raw_durations, bins=30, alpha=0.35, label="Raw (untrimmed)", color="gray")
    for db in sweep:
        vals = df_all[df_all["requested_top_db"] == db]["final_duration_sec"].to_numpy()
        ax.hist(vals, bins=30, histtype="step", linewidth=1.8, label=f"top_db={int(db)}")
    s30 = overall_summaries.get("30")
    if s30:
        ax.axvline(s30["duration_p95_sec"], color="orange", linestyle="--", label=f"db=30 p95 ({s30['duration_p95_sec']:.2f}s)")
        ax.axvline(s30["duration_p99_sec"], color="red", linestyle="--", label=f"db=30 p99 ({s30['duration_p99_sec']:.2f}s)")
    ax.set_title("Train Trimmed Duration Distribution (Actors 1–16)")
    ax.set_xlabel("Duration (s)")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # 2. Candidate max energy loss (%) by emotion & top_db
    ax = axes[0, 1]
    x = np.arange(len(EMOTION_LABELS))
    width = 0.19
    for idx, db in enumerate(sweep):
        sub = df_emotion[df_emotion["top_db"] == db].set_index("emotion").loc[list(EMOTION_LABELS)]
        ax.bar(x + (idx - 1.5) * width, sub["cand_energy_loss_p95_pct"], width=width, label=f"top_db={int(db)}")
    ax.axhline(5.0, color="red", linestyle="--", linewidth=1.2, label="5% safeguard")
    ax.set_xticks(x)
    ax.set_xticklabels(EMOTION_LABELS, rotation=25)
    ax.set_ylabel("Candidate 95th-pct Energy Loss (%)")
    ax.set_title("95th-Percentile Energy Loss by Emotion (Pre-Fallback)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # 3. Median silence removed (%) by emotion & top_db
    ax = axes[1, 0]
    for idx, db in enumerate(sweep):
        sub = df_emotion[df_emotion["top_db"] == db].set_index("emotion").loc[list(EMOTION_LABELS)]
        ax.bar(x + (idx - 1.5) * width, sub["removed_median_pct"], width=width, label=f"top_db={int(db)}")
    ax.set_xticks(x)
    ax.set_xticklabels(EMOTION_LABELS, rotation=25)
    ax.set_ylabel("Median Duration Removed (%)")
    ax.set_title("Median Silence Removed by Emotion (with 120 ms Collar)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # 4. Fallback events count per top_db
    ax = axes[1, 1]
    fbs = [overall_summaries[f"{int(db)}"]["fallback_count"] for db in sweep]
    over5 = [overall_summaries[f"{int(db)}"]["candidate_over_5pct_count"] for db in sweep]
    under_min = [overall_summaries[f"{int(db)}"]["candidate_under_min_dur_count"] for db in sweep]
    x2 = np.arange(len(sweep))
    ax.bar(x2 - 0.25, fbs, width=0.25, label="Total fallbacks")
    ax.bar(x2, over5, width=0.25, label="Energy loss > 5%")
    ax.bar(x2 + 0.25, under_min, width=0.25, label="Duration < 0.6s")
    ax.set_xticks(x2)
    ax.set_xticklabels([f"top_db={int(db)}" for db in sweep])
    ax.set_ylabel("Number of Recordings")
    ax.set_title("Safeguard Trigger Counts (Actors 1–16, n=960)")
    max_y = max(max(fbs), max(over5), max(under_min), 1)
    ax.set_ylim(0, max_y + 0.5)
    for i, v in enumerate(fbs):
        ax.text(i - 0.25, v + 0.04 * max_y, str(v), ha="center", va="bottom", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _plot_quiet_waveforms(loaded, cfg: ExperimentConfig, output_path) -> None:
    """Plot quietest training recording per emotion with raw vs trimmed boundaries."""
    sr = cfg.sample_rate
    by_emotion = {}
    for rec, audio in loaded:
        rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
        emo = rec["emotion_name"]
        if emo not in by_emotion or rms < by_emotion[emo][0]:
            by_emotion[emo] = (rms, rec, audio)

    fig, axes = plt.subplots(len(EMOTION_LABELS), 2, figsize=(15, 16), sharex=False)
    for row_idx, emo in enumerate(EMOTION_LABELS):
        rms, rec, audio = by_emotion[emo]
        t_raw = np.arange(len(audio)) / sr

        trimmed, info = trim_silence_guarded(audio, cfg, top_db=30.0)
        s_sec = info.final_start_sample / sr
        e_sec = info.final_end_sample / sr

        ax_raw = axes[row_idx, 0]
        ax_raw.plot(t_raw, audio, linewidth=0.6, color="#2c5282")
        ax_raw.axvline(s_sec, color="red", linestyle="--", linewidth=1.2, label="start")
        ax_raw.axvline(e_sec, color="green", linestyle="--", linewidth=1.2, label="end")
        # Show collar-adjusted region shading
        ax_raw.axvspan(s_sec, e_sec, color="gold", alpha=0.18)
        fb_tag = " [FALLBACK]" if info.fallback_used else ""
        ax_raw.set_title(
            f"RAW quietest {emo}: {rec['filename']} (RMS={rms:.4f}, E_loss={info.final_energy_loss_pct:.2f}%){fb_tag}",
            fontsize=9,
        )
        ax_raw.set_ylabel("Amp")
        if row_idx == 0:
            ax_raw.legend(loc="upper right", fontsize=7)

        ax_trim = axes[row_idx, 1]
        t_trim = np.arange(len(trimmed)) / sr
        ax_trim.plot(t_trim, trimmed, linewidth=0.6, color="#2b6cb0")
        ax_trim.set_title(
            f"TRIMMED (top_db={info.applied_top_db}, +{int(cfg.trim_collar_ms)}ms collar): "
            f"{info.raw_duration_sec:.2f}s → {info.final_duration_sec:.2f}s (-{info.final_removed_pct:.1f}%)",
            fontsize=9,
        )
        ax_trim.set_xlim(0, max(t_raw[-1], 0.1))

    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    run_silence_trim_audit()
