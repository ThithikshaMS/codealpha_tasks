"""REVELIO — Speech Emotion Recognition (Refined Luxury Editorial Web Application).

Frontend-only refinement preserving the existing Stage 2 RBF-SVM model
(`models/stage2_best_rbf_svm.joblib`) and Stage 3 inference module
(`inference/predict.py`). Zero changes to ML, preprocessing, or test data.
"""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Optional

import altair as alt
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from inference.predict import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_MODEL_PATH,
    InvalidAudioError,
    ModelArtifactError,
    load_artifacts,
    predict_emotion_from_bytes,
    preview_wav_bytes,
)

# ---------------------------------------------------------------------------
# Brand foundation & exact emotion-to-colour mapping
# ---------------------------------------------------------------------------
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
WAND_PATH = ASSETS_DIR / "revelio_wand.png"
FEATHER_PATH = ASSETS_DIR / "feather.png"

st.set_page_config(
    page_title="REVELIO · Speech Emotion Recognition",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

EMOTION_META = {
    "neutral": {"label": "Neutral", "color": "#8FAFC4", "dark_face": False},
    "calm": {"label": "Calm", "color": "#C5D1BE", "dark_face": False},
    "happy": {"label": "Happy", "color": "#C3D6A4", "dark_face": False},
    "sad": {"label": "Sad", "color": "#367588", "dark_face": True},
    "angry": {"label": "Angry", "color": "#B2AC88", "dark_face": False},
    "fearful": {"label": "Fearful", "color": "#8FAF9A", "dark_face": False},
    "disgust": {"label": "Disgust", "color": "#C2E5D3", "dark_face": False},
    # Complementary warm pastel derived from the beige/ivory brand foundation (#C6A47E + #E5D9C8)
    "surprised": {"label": "Surprised", "color": "#DAC6AB", "dark_face": False},
}
EMOTION_ORDER = list(EMOTION_META.keys())


# ---------------------------------------------------------------------------
# Custom vector emotion facial illustrations (NO default yellow emojis)
# Actual face disc & dimensional shading use each emotion's assigned colour.
# ---------------------------------------------------------------------------
def emotion_svg(key: str, size: int = 34) -> str:
    """Return a clean, rounded vector facial illustration colored with the emotion's exact pastel."""
    meta = EMOTION_META[key]
    face = meta["color"]
    ink = "#F5EFE6" if meta["dark_face"] else "#2E1C16"
    rim = "rgba(46,28,22,0.20)" if not meta["dark_face"] else "rgba(245,239,230,0.22)"
    blush = "rgba(255,250,242,0.28)" if not meta["dark_face"] else "rgba(229,217,200,0.16)"
    grad_id = f"eg_{key}_{size}"

    # Distinct, expressive, restrained facial geometry per emotion
    if key == "neutral":
        features = (
            f'<circle cx="23.5" cy="27.5" r="2.7" fill="{ink}"/>'
            f'<circle cx="40.5" cy="27.5" r="2.7" fill="{ink}"/>'
            f'<line x1="23" y1="41.5" x2="41" y2="41.5" stroke="{ink}" stroke-width="2.7" stroke-linecap="round"/>'
        )
    elif key == "calm":
        features = (
            f'<path d="M18.5 28.5 Q23.5 32.5 28.5 28.5" fill="none" stroke="{ink}" stroke-width="2.5" stroke-linecap="round"/>'
            f'<path d="M35.5 28.5 Q40.5 32.5 45.5 28.5" fill="none" stroke="{ink}" stroke-width="2.5" stroke-linecap="round"/>'
            f'<ellipse cx="17.5" cy="35.5" rx="4.2" ry="2.4" fill="{blush}"/>'
            f'<ellipse cx="46.5" cy="35.5" rx="4.2" ry="2.4" fill="{blush}"/>'
            f'<path d="M24 40.5 Q32 45.5 40 40.5" fill="none" stroke="{ink}" stroke-width="2.5" stroke-linecap="round"/>'
        )
    elif key == "happy":
        features = (
            f'<path d="M18.5 29 Q23.5 23 28.5 29" fill="none" stroke="{ink}" stroke-width="2.6" stroke-linecap="round"/>'
            f'<path d="M35.5 29 Q40.5 23 45.5 29" fill="none" stroke="{ink}" stroke-width="2.6" stroke-linecap="round"/>'
            f'<ellipse cx="17" cy="35.5" rx="4.4" ry="2.5" fill="{blush}"/>'
            f'<ellipse cx="47" cy="35.5" rx="4.4" ry="2.5" fill="{blush}"/>'
            f'<path d="M21 38.5 Q32 50 43 38.5" fill="none" stroke="{ink}" stroke-width="2.8" stroke-linecap="round"/>'
        )
    elif key == "sad":
        features = (
            f'<path d="M18.5 22 Q23 19.5 27.5 21.5" fill="none" stroke="{ink}" stroke-width="2.2" stroke-linecap="round"/>'
            f'<path d="M45.5 22 Q41 19.5 36.5 21.5" fill="none" stroke="{ink}" stroke-width="2.2" stroke-linecap="round"/>'
            f'<circle cx="23.5" cy="29" r="2.6" fill="{ink}"/>'
            f'<circle cx="40.5" cy="29" r="2.6" fill="{ink}"/>'
            f'<path d="M43 34 C43 34 46.2 38.2 46.2 40.4 A3.2 3.2 0 0 1 39.8 40.4 C39.8 38.2 43 34 43 34 Z" fill="#E5D9C8" opacity="0.92"/>'
            f'<path d="M22.5 44.5 Q32 37.5 41.5 44.5" fill="none" stroke="{ink}" stroke-width="2.6" stroke-linecap="round"/>'
        )
    elif key == "angry":
        features = (
            f'<path d="M17.5 21.5 L28 25.8" stroke="{ink}" stroke-width="2.6" stroke-linecap="round"/>'
            f'<path d="M46.5 21.5 L36 25.8" stroke="{ink}" stroke-width="2.6" stroke-linecap="round"/>'
            f'<circle cx="23.5" cy="30.5" r="2.6" fill="{ink}"/>'
            f'<circle cx="40.5" cy="30.5" r="2.6" fill="{ink}"/>'
            f'<path d="M22.5 44 Q32 38.5 41.5 44" fill="none" stroke="{ink}" stroke-width="2.7" stroke-linecap="round"/>'
        )
    elif key == "fearful":
        features = (
            f'<path d="M18 20.5 Q23 17 28 19.5" fill="none" stroke="{ink}" stroke-width="2.1" stroke-linecap="round"/>'
            f'<path d="M46 20.5 Q41 17 36 19.5" fill="none" stroke="{ink}" stroke-width="2.1" stroke-linecap="round"/>'
            f'<circle cx="23.5" cy="28.5" r="3.6" fill="rgba(251,247,241,0.72)" stroke="{ink}" stroke-width="1.9"/>'
            f'<circle cx="23.5" cy="28.5" r="1.7" fill="{ink}"/>'
            f'<circle cx="40.5" cy="28.5" r="3.6" fill="rgba(251,247,241,0.72)" stroke="{ink}" stroke-width="1.9"/>'
            f'<circle cx="40.5" cy="28.5" r="1.7" fill="{ink}"/>'
            f'<path d="M23 42.5 Q27.5 39 32 42.5 Q36.5 46 41 42.5" fill="none" stroke="{ink}" stroke-width="2.5" stroke-linecap="round"/>'
        )
    elif key == "disgust":
        features = (
            f'<path d="M18 23.5 L28 21.5" stroke="{ink}" stroke-width="2.2" stroke-linecap="round"/>'
            f'<path d="M36 22.5 L46 24.5" stroke="{ink}" stroke-width="2.2" stroke-linecap="round"/>'
            f'<path d="M19 29.5 L27.5 29.5" stroke="{ink}" stroke-width="2.6" stroke-linecap="round"/>'
            f'<path d="M36.5 29.5 L45 27.8" stroke="{ink}" stroke-width="2.6" stroke-linecap="round"/>'
            f'<path d="M22 42.8 Q27 38.8 32.5 41.5 Q37.5 44 42.5 39.2" fill="none" stroke="{ink}" stroke-width="2.6" stroke-linecap="round"/>'
        )
    else:  # surprised
        features = (
            f'<path d="M18 19.5 Q23.5 15.5 28.5 19" fill="none" stroke="{ink}" stroke-width="2.1" stroke-linecap="round"/>'
            f'<path d="M35.5 19 Q40.5 15.5 46 19.5" fill="none" stroke="{ink}" stroke-width="2.1" stroke-linecap="round"/>'
            f'<circle cx="23.5" cy="28.5" r="3.4" fill="rgba(251,247,241,0.75)" stroke="{ink}" stroke-width="1.9"/>'
            f'<circle cx="23.5" cy="28.5" r="1.6" fill="{ink}"/>'
            f'<circle cx="40.5" cy="28.5" r="3.4" fill="rgba(251,247,241,0.75)" stroke="{ink}" stroke-width="1.9"/>'
            f'<circle cx="40.5" cy="28.5" r="1.6" fill="{ink}"/>'
            f'<ellipse cx="32" cy="42.5" rx="4.6" ry="5.6" fill="none" stroke="{ink}" stroke-width="2.5"/>'
        )

    return (
        f'<svg viewBox="0 0 64 64" width="{size}" height="{size}" style="display:block;flex-shrink:0;" aria-label="{meta["label"]} emotion illustration">'
        f'<defs><radialGradient id="{grad_id}" cx="34%" cy="28%" r="72%">'
        f'<stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.34"/>'
        f'<stop offset="55%" stop-color="{face}" stop-opacity="0"/>'
        f'<stop offset="100%" stop-color="#2E1C16" stop-opacity="0.18"/>'
        f'</radialGradient></defs>'
        f'<circle cx="32" cy="32" r="29" fill="{face}"/>'
        f'<circle cx="32" cy="32" r="29" fill="url(#{grad_id})" stroke="{rim}" stroke-width="1.4"/>'
        f'<ellipse cx="24" cy="17.5" rx="9" ry="4" fill="#FFFFFF" opacity="0.22" transform="rotate(-14 24 17.5)"/>'
        f'{features}'
        f'</svg>'
    )


def header_audio_icon() -> str:
    """Minimal monoline audio waveform emblem for the left side of the main header."""
    return (
        '<svg viewBox="0 0 28 28" width="24" height="24" style="display:block;flex-shrink:0;" aria-hidden="true">'
        '<rect x="1.5" y="1.5" width="25" height="25" rx="7" fill="#EFE6D8" stroke="#98734F" stroke-width="1.1"/>'
        '<line x1="7" y1="12" x2="7" y2="16" stroke="#43291F" stroke-width="1.8" stroke-linecap="round"/>'
        '<line x1="10.5" y1="8.5" x2="10.5" y2="19.5" stroke="#43291F" stroke-width="1.8" stroke-linecap="round"/>'
        '<line x1="14" y1="6.5" x2="14" y2="21.5" stroke="#98734F" stroke-width="1.9" stroke-linecap="round"/>'
        '<line x1="17.5" y1="9.5" x2="17.5" y2="18.5" stroke="#43291F" stroke-width="1.8" stroke-linecap="round"/>'
        '<line x1="21" y1="12" x2="21" y2="16" stroke="#43291F" stroke-width="1.8" stroke-linecap="round"/>'
        '</svg>'
    )


def header_wand_icon() -> str:
    """Refined minimalist antique wand emblem for the right side of the main header."""
    return (
        '<svg viewBox="0 0 28 28" width="22" height="22" style="display:block;flex-shrink:0;" aria-hidden="true">'
        '<line x1="5" y1="23" x2="19.5" y2="8.5" stroke="#43291F" stroke-width="2.2" stroke-linecap="round"/>'
        '<line x1="8.5" y1="19.5" x2="11" y2="17" stroke="#98734F" stroke-width="2.6" stroke-linecap="round"/>'
        '<polygon points="19.5,8.5 21.5,4.8 23.6,6.9" fill="#E5D9C8" stroke="#98734F" stroke-width="1.1" stroke-linejoin="round"/>'
        '<circle cx="22.8" cy="4.2" r="1.0" fill="#C6A47E"/>'
        '</svg>'
    )


# ---------------------------------------------------------------------------
# Safe HTML & cached resource helpers
# ---------------------------------------------------------------------------
def render_html(html: str) -> None:
    """Render HTML cleanly with zero leading indentation to prevent Markdown code blocks."""
    compact = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_asset_data_uri(path_str: str) -> str:
    p = Path(path_str)
    if not p.is_file():
        return ""
    return f"data:image/png;base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"


@st.cache_resource(show_spinner=False)
def get_cached_artifacts():
    return load_artifacts(
        model_path=DEFAULT_MODEL_PATH,
        config_path=DEFAULT_CONFIG_PATH,
        use_cache=True,
    )


# ---------------------------------------------------------------------------
# Global CSS — luxury editorial typography + beige/espresso + pastel emotions
# ---------------------------------------------------------------------------
def inject_global_styles() -> None:
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@600;700;800&family=Cormorant+Garamond:ital,wght@0,500;0,600;0,700;1,400;1,500;1,600&family=DM+Sans:wght@400;500;600;700&display=swap');

    :root {
        --sand: #C6A47E;
        --ivory: #E5D9C8;
        --espresso: #43291F;
        --cream: #F5EFE6;
        --parchment: #FBF7F1;
        --bronze: #98734F;
        --chocolate: #2E1C16;
        --taupe: #6E5242;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        color: var(--espresso);
    }

    .stApp {
        background-color: var(--cream);
        background-image:
            radial-gradient(ellipse 85% 65% at 50% 0%, rgba(251, 247, 241, 0.96) 0%, rgba(245, 239, 230, 0.93) 56%, rgba(229, 217, 200, 0.88) 100%),
            url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='180' height='180'%3E%3Cfilter id='p'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.82' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='180' height='180' filter='url(%23p)' opacity='0.04'/%3E%3C/svg%3E");
        color: var(--espresso);
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 1220px;
        padding-top: 1.15rem;
        padding-bottom: 2.6rem;
    }

    /* Sidebar — warm ivory editorial panel */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #EFE6D8 0%, #E5D9C8 100%);
        border-right: 1px solid rgba(152, 115, 79, 0.34);
    }
    section[data-testid="stSidebar"] * { color: var(--espresso); }

    .sb-brand {
        text-align: center;
        padding: 0.7rem 0.5rem 0.9rem 0.5rem;
        margin-bottom: 0.85rem;
        border-bottom: 1px solid rgba(152, 115, 79, 0.32);
    }
    .sb-brand-mark {
        font-family: 'Cinzel', 'Cormorant Garamond', Georgia, serif;
        font-size: 1.4rem;
        font-weight: 700;
        letter-spacing: 0.2em;
        color: var(--chocolate);
    }
    .sb-brand-sub {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-style: italic;
        font-size: 0.88rem;
        color: var(--taupe);
        margin-top: 0.16rem;
    }
    .sb-card {
        background: rgba(251, 247, 241, 0.82);
        border: 1px solid rgba(152, 115, 79, 0.28);
        border-radius: 14px;
        padding: 0.82rem 0.92rem;
        margin-bottom: 0.78rem;
        font-size: 0.81rem;
        line-height: 1.55;
        color: var(--espresso);
        box-shadow: 0 3px 12px rgba(46, 28, 22, 0.04);
    }
    .sb-title {
        font-size: 0.67rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.13em;
        color: var(--bronze);
        margin-bottom: 0.35rem;
    }
    .sb-card code {
        background: rgba(198, 164, 126, 0.2);
        color: var(--chocolate);
        padding: 0.08rem 0.34rem;
        border-radius: 5px;
        font-size: 0.75rem;
    }

    /* Main Application Header Bar (Left: Speech Emotion AI | Right: REVELIO) */
    .rev-topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.65rem 1.05rem;
        margin-bottom: 1.0rem;
        background: rgba(251, 247, 241, 0.82);
        border: 1px solid rgba(152, 115, 79, 0.30);
        border-radius: 14px;
        box-shadow: 0 4px 16px rgba(46, 28, 22, 0.04);
    }
    .rev-topbar-left, .rev-topbar-right {
        display: inline-flex;
        align-items: center;
        gap: 0.6rem;
    }
    .rev-topbar-title {
        font-size: 0.92rem;
        font-weight: 700;
        color: var(--espresso);
        letter-spacing: 0.02em;
    }
    .rev-topbar-brand {
        font-family: 'Cinzel', 'Cormorant Garamond', Georgia, serif;
        font-size: 1.02rem;
        font-weight: 700;
        letter-spacing: 0.22em;
        color: var(--chocolate);
    }

    /* Editorial Hero Banner */
    .rev-hero {
        position: relative;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.5rem;
        background: linear-gradient(135deg, #2E1C16 0%, #43291F 58%, #543629 100%);
        border: 1px solid rgba(198, 164, 126, 0.42);
        border-radius: 22px;
        padding: 2.0rem 2.25rem 1.85rem 2.25rem;
        box-shadow: 0 18px 42px rgba(46, 28, 22, 0.16), inset 0 1px 0 rgba(229, 217, 200, 0.16);
        margin-bottom: 1.45rem;
    }
    .rev-hero::before {
        content: "";
        position: absolute;
        inset: 9px;
        border-radius: 15px;
        border: 1px solid rgba(198, 164, 126, 0.22);
        pointer-events: none;
    }
    .rev-hero-feather-wrap {
        position: relative;
        z-index: 2;
        flex: 0 0 auto;
        display: flex;
        align-items: center;
        justify-content: center;
        padding-right: 0.25rem;
    }
    .rev-hero-feather {
        display: block;
        width: auto;
        height: auto;
        max-height: 255px;
        max-width: 210px;
        object-fit: contain;
        opacity: 0.96;
        pointer-events: none;
    }
    .rev-hero-content {
        position: relative;
        z-index: 2;
        flex: 1 1 auto;
        min-width: 0;
        max-width: 780px;
    }
    .rev-kicker {
        display: inline-block;
        font-size: 0.68rem;
        font-weight: 600;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: #E5D9C8;
        border: 1px solid rgba(198, 164, 126, 0.40);
        background: rgba(198, 164, 126, 0.11);
        padding: 0.26rem 0.85rem;
        border-radius: 999px;
        margin-bottom: 0.72rem;
    }
    .rev-title,
    .rev-hero h1.rev-title,
    [data-testid="stMarkdownContainer"] h1.rev-title,
    .stMarkdown h1.rev-title {
        font-family: 'Cinzel', 'Cormorant Garamond', Georgia, serif;
        font-size: clamp(2.15rem, 4.4vw, 3.1rem);
        font-weight: 700;
        letter-spacing: 0.22em;
        line-height: 1.08;
        color: #E5D9C8 !important;
        -webkit-text-fill-color: #E5D9C8 !important;
        opacity: 1 !important;
        margin: 0 0 0.28rem 0;
    }
    .rev-tagline {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-style: italic;
        font-size: 1.28rem;
        color: #DEC49E;
        margin: 0 0 0.62rem 0;
        letter-spacing: 0.025em;
    }
    .rev-desc {
        font-size: 0.91rem;
        color: rgba(245, 239, 230, 0.86);
        line-height: 1.56;
        margin: 0;
        max-width: 660px;
    }
    .rev-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.52rem;
        margin-top: 1.18rem;
    }
    .rev-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
        background: rgba(245, 239, 230, 0.10);
        border: 1px solid rgba(229, 217, 200, 0.26);
        color: #F5EFE6;
        padding: 0.28rem 0.78rem 0.28rem 0.34rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 500;
        letter-spacing: 0.02em;
    }
    .rev-pill-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        display: inline-block;
    }

    /* Section headings */
    .sec-kicker {
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: var(--bronze);
        margin-bottom: 0.18rem;
    }
    .sec-title {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 1.72rem;
        font-weight: 700;
        color: var(--chocolate);
        line-height: 1.14;
        margin: 0 0 0.75rem 0;
        padding-bottom: 0.4rem;
        border-bottom: 1px solid rgba(152, 115, 79, 0.28);
    }

    /* Metadata boxes */
    .meta-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.55rem;
        margin: 0.72rem 0 0.9rem 0;
    }
    .meta-box {
        background: #FBF7F1;
        border: 1px solid rgba(152, 115, 79, 0.28);
        border-radius: 12px;
        padding: 0.56rem 0.6rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(46, 28, 22, 0.03);
    }
    .meta-k {
        font-size: 0.64rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: var(--bronze);
        font-weight: 700;
    }
    .meta-v {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 1.08rem;
        font-weight: 700;
        color: var(--chocolate);
        margin-top: 0.08rem;
    }

    /* Predicted Emotion Hero Card */
    .pred-hero {
        border-radius: 18px;
        padding: 1.32rem 1.48rem;
        box-shadow: 0 10px 28px rgba(67, 41, 31, 0.09);
        margin-bottom: 1.05rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        background: linear-gradient(135deg, #FBF7F1 0%, #EFE6D8 100%);
        border: 1.5px solid var(--sand);
    }
    .pred-left {
        display: flex;
        align-items: center;
        gap: 0.95rem;
    }
    .pred-face-wrap {
        width: 62px;
        height: 62px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        background: #FBF7F1;
        box-shadow: 0 5px 16px rgba(46, 28, 22, 0.12);
    }
    .pred-kicker {
        font-size: 0.67rem;
        font-weight: 700;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: var(--bronze);
    }
    .pred-emotion {
        font-family: 'Cinzel', 'Cormorant Garamond', Georgia, serif;
        font-size: 1.82rem;
        font-weight: 700;
        color: var(--chocolate);
        letter-spacing: 0.08em;
        line-height: 1.12;
        margin-top: 0.1rem;
    }
    .pred-runner {
        display: flex;
        align-items: center;
        gap: 0.4rem;
        font-size: 0.81rem;
        color: var(--taupe);
        margin-top: 0.28rem;
        flex-wrap: wrap;
    }
    .pred-score { text-align: right; }
    .pred-pct {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 2.5rem;
        font-weight: 700;
        color: var(--espresso);
        line-height: 0.95;
    }
    .pred-pct-label {
        font-size: 0.65rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--bronze);
        margin-top: 0.26rem;
    }

    /* All Emotion Scores grid (zero-indent safe HTML) */
    .scores-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.62rem;
        margin-top: 0.5rem;
        margin-bottom: 0.85rem;
    }
    .score-card {
        background: #FBF7F1;
        border: 1px solid rgba(152, 115, 79, 0.26);
        border-radius: 14px;
        padding: 0.68rem 0.82rem 0.72rem 0.82rem;
        box-shadow: 0 3px 10px rgba(46, 28, 22, 0.035);
    }
    .score-card-top {
        background: linear-gradient(135deg, #FBF7F1 0%, #EFE6D8 100%);
        border: 1.6px solid #43291F;
        box-shadow: 0 6px 18px rgba(67, 41, 31, 0.10);
    }
    .score-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin-bottom: 0.48rem;
    }
    .score-ident {
        display: flex;
        align-items: center;
        gap: 0.52rem;
    }
    .score-name {
        font-weight: 700;
        font-size: 0.88rem;
        color: var(--chocolate);
    }
    .score-top-badge {
        display: inline-block;
        font-size: 0.61rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #F5EFE6;
        background: #43291F;
        padding: 0.12rem 0.44rem;
        border-radius: 999px;
        margin-left: 0.28rem;
        vertical-align: middle;
    }
    .score-pct {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 1.15rem;
        font-weight: 700;
        color: var(--espresso);
    }
    .score-track {
        width: 100%;
        height: 8px;
        background: #E5D9C8;
        border-radius: 999px;
        overflow: hidden;
    }
    .score-fill {
        height: 100%;
        border-radius: 999px;
    }

    /* Empty states & disclaimer */
    .empty-card {
        background: rgba(251, 247, 241, 0.74);
        border: 1.25px dashed rgba(152, 115, 79, 0.46);
        border-radius: 18px;
        padding: 2.35rem 1.5rem;
        text-align: center;
    }
    .empty-glyph {
        font-size: 1.75rem;
        color: var(--bronze);
        margin-bottom: 0.4rem;
    }
    .empty-title {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 1.38rem;
        font-weight: 700;
        color: var(--chocolate);
        margin-bottom: 0.3rem;
    }
    .empty-text {
        font-size: 0.88rem;
        color: var(--taupe);
        max-width: 390px;
        margin: 0 auto;
        line-height: 1.56;
    }
    .rev-disclaimer {
        background: rgba(235, 224, 209, 0.78);
        border: 1px solid rgba(152, 115, 79, 0.32);
        border-left: 3.5px solid var(--bronze);
        border-radius: 12px;
        padding: 0.9rem 1.18rem;
        color: var(--espresso);
        font-size: 0.82rem;
        line-height: 1.55;
        margin-top: 1.35rem;
    }

    /* Native controls polish */
    button[data-baseweb="tab"] { font-weight: 600 !important; color: var(--taupe) !important; }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: var(--chocolate) !important;
        border-bottom-color: var(--bronze) !important;
    }
    div[data-testid="stFileUploaderDropzone"] {
        background: rgba(251, 247, 241, 0.85) !important;
        border: 1.25px dashed rgba(152, 115, 79, 0.55) !important;
        border-radius: 14px !important;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #43291F 0%, #2E1C16 100%) !important;
        color: #F5EFE6 !important;
        border: 1px solid rgba(198, 164, 126, 0.55) !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        letter-spacing: 0.04em !important;
        padding: 0.68rem 1.2rem !important;
        box-shadow: 0 6px 18px rgba(46, 28, 22, 0.22) !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #563629 0%, #43291F 100%) !important;
        border-color: var(--sand) !important;
        transform: translateY(-1px);
    }
    div.stButton > button[kind="secondary"] {
        background: rgba(251, 247, 241, 0.92) !important;
        color: var(--espresso) !important;
        border: 1px solid rgba(152, 115, 79, 0.52) !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        transition: all 0.18s ease !important;
    }
    div.stButton > button[kind="secondary"]:hover {
        background: #EDE1D0 !important;
        border-color: var(--espresso) !important;
    }

    /* ======================================================================
       REVELIO — REFINED, HIGH-LEGIBILITY CINEMATIC OPENING SCREEN
       ====================================================================== */
    #revelio-intro {
        position: fixed;
        inset: 0;
        z-index: 999999;
        display: flex;
        align-items: center;
        justify-content: center;
        overflow: hidden;
        background-color: #F5EFE6;
        background-image:
            radial-gradient(ellipse 72% 64% at 50% 48%, #FBF8F3 0%, #F5EFE6 54%, #E5D9C8 100%),
            url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='220' height='220'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.78' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='220' height='220' filter='url(%23n)' opacity='0.045'/%3E%3C/svg%3E");
        animation: revOverlayExit 0.9s cubic-bezier(0.45, 0, 0.2, 1) 4.95s forwards;
    }
    .rev-intro-frame {
        position: absolute;
        inset: 22px;
        border: 1px solid rgba(152, 115, 79, 0.30);
        border-radius: 16px;
        pointer-events: none;
        animation: revSoftFade 1.0s ease 0.08s both;
    }
    .rev-intro-frame::before {
        content: "";
        position: absolute;
        inset: 7px;
        border: 1px solid rgba(198, 164, 126, 0.20);
        border-radius: 11px;
    }

    /* Centerpiece wordmark — razor-sharp Cinzel in deep espresso #43291F */
    .rev-intro-center {
        position: relative;
        z-index: 4;
        text-align: center;
        padding: 0 1.8rem;
    }
    .rev-intro-word {
        display: inline-flex;
        align-items: baseline;
        justify-content: center;
        gap: clamp(0.18rem, 1.0vw, 0.68rem);
        font-family: 'Cinzel', 'Cormorant Garamond', Georgia, serif;
        font-weight: 700;
        font-size: clamp(2.85rem, 8.4vw, 6.35rem);
        line-height: 1.06;
        color: #43291F;
        letter-spacing: 0.14em;
        -webkit-font-smoothing: antialiased;
    }
    .rev-letter {
        display: inline-block;
        opacity: 0;
        transform: translateY(15px) scale(0.94);
        animation: revLetterReveal 0.78s cubic-bezier(0.22, 1, 0.36, 1) forwards;
    }
    .rev-l1 { animation-delay: 0.65s; }
    .rev-l2 { animation-delay: 0.85s; }
    .rev-l3 { animation-delay: 1.05s; }
    .rev-l4 { animation-delay: 1.25s; }
    .rev-l5 { animation-delay: 1.45s; }
    .rev-l6 { animation-delay: 1.65s; }
    .rev-l7 { animation-delay: 1.85s; }

    .rev-divider {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 14px;
        margin: 1.0rem auto 0.9rem auto;
        width: min(360px, 66vw);
        opacity: 0;
        transform: scaleX(0.25);
        animation: revRuleDraw 0.8s cubic-bezier(0.22, 1, 0.36, 1) 2.25s forwards;
    }
    .rev-divider-line {
        flex: 1;
        height: 1px;
        background: linear-gradient(90deg, rgba(152, 115, 79, 0.0) 0%, #98734F 50%, rgba(152, 115, 79, 0.0) 100%);
    }
    .rev-divider-diamond {
        width: 7px;
        height: 7px;
        background: #98734F;
        transform: rotate(45deg);
    }
    .rev-intro-tagline {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-style: italic;
        font-weight: 600;
        font-size: clamp(1.18rem, 2.25vw, 1.68rem);
        letter-spacing: 0.03em;
        color: #43291F;
        opacity: 0;
        transform: translateY(9px);
        animation: revTaglineFade 1.0s ease 2.55s forwards;
    }

    @keyframes revSoftFade { from { opacity: 0; } to { opacity: 1; } }
    @keyframes revOverlayExit {
        0% { opacity: 1; visibility: visible; }
        100% { opacity: 0; visibility: hidden; pointer-events: none; }
    }
    @keyframes revLetterReveal {
        0% {
            opacity: 0;
            transform: translateY(15px) scale(0.94);
            color: #98734F;
            text-shadow: 0 0 12px rgba(198, 164, 126, 0.55);
        }
        42% {
            opacity: 1;
            transform: translateY(-1px) scale(1.01);
            color: #5C3A28;
            text-shadow: 0 0 8px rgba(198, 164, 126, 0.28);
        }
        100% {
            opacity: 1;
            transform: translateY(0) scale(1);
            color: #43291F;
            text-shadow: none;
        }
    }
    @keyframes revRuleDraw {
        0% { opacity: 0; transform: scaleX(0.2); }
        100% { opacity: 1; transform: scaleX(1); }
    }
    @keyframes revTaglineFade {
        0% { opacity: 0; transform: translateY(9px); }
        100% { opacity: 1; transform: translateY(0); }
    }

    @media (max-width: 900px) {
        .meta-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .scores-grid { grid-template-columns: 1fr; }
        .pred-hero { flex-direction: column; align-items: flex-start; }
        .pred-score { text-align: left; }
        .rev-hero { flex-direction: column; align-items: flex-start; padding: 1.45rem 1.35rem; }
        .rev-hero-feather-wrap { align-self: flex-end; padding-right: 0; }
        .rev-hero-feather { max-height: 170px; max-width: 140px; }
        .rev-topbar { padding: 0.55rem 0.8rem; }
    }
    @media (prefers-reduced-motion: reduce) {
        #revelio-intro { animation: revOverlayExit 0.45s ease 0.6s forwards; }
        .rev-letter, .rev-divider, .rev-intro-tagline {
            animation-duration: 0.01s !important;
            animation-delay: 0s !important;
            opacity: 1 !important;
            transform: none !important;
        }
    }
    </style>
    """
    render_html(css)


def render_opening_screen() -> None:
    """Render full-screen opening animation with centred REVELIO title, divider, and tagline."""
    letters_html = "".join(
        f'<span class="rev-letter rev-l{i+1}">{ch}</span>'
        for i, ch in enumerate("REVELIO")
    )

    overlay = (
        f'<div id="revelio-intro">'
        f'<div class="rev-intro-frame"></div>'
        f'<div class="rev-intro-center">'
        f'<div class="rev-intro-word">{letters_html}</div>'
        f'<div class="rev-divider"><span class="rev-divider-line"></span>'
        f'<span class="rev-divider-diamond"></span>'
        f'<span class="rev-divider-line"></span></div>'
        f'<div class="rev-intro-tagline">Reveal the emotion behind the words.</div>'
        f'</div>'
        f'</div>'
    )
    render_html(overlay)


# ---------------------------------------------------------------------------
# Charts (consistent emotion-specific pastel palette)
# ---------------------------------------------------------------------------
def render_waveform_figure(
    waveform: np.ndarray,
    sample_rate: int,
    trim_start_sec: float,
    trim_end_sec: float,
) -> plt.Figure:
    max_points = 4500
    step = max(1, len(waveform) // max_points)
    y = waveform[::step]
    t = np.arange(len(y)) * step / sample_rate

    fig, ax = plt.subplots(figsize=(7.2, 2.4), facecolor="#FBF7F1")
    ax.set_facecolor("#F5EFE6")

    ax.axvspan(trim_start_sec, trim_end_sec, color="#E5D9C8", alpha=0.88, zorder=0, label="Active speech (kept)")
    ax.plot(t, y, color="#43291F", linewidth=0.78, alpha=0.92, zorder=2)
    ax.axhline(0.0, color="#C6A47E", linewidth=0.75, zorder=1)
    ax.axvline(trim_start_sec, color="#98734F", linestyle="--", linewidth=1.0, alpha=0.9, zorder=3)
    ax.axvline(trim_end_sec, color="#98734F", linestyle="--", linewidth=1.0, alpha=0.9, zorder=3)

    ax.set_xlim(0, max(float(len(waveform) / sample_rate), 0.1))
    ax.set_xlabel("Time (seconds)", fontsize=8.5, color="#6E5242", labelpad=4)
    ax.set_ylabel("Amplitude", fontsize=8.5, color="#6E5242")
    ax.tick_params(axis="both", labelsize=7.5, colors="#6E5242")
    ax.grid(axis="y", color="#DFD1BE", linewidth=0.65, alpha=0.85)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#C6A47E")

    leg = ax.legend(loc="upper right", frameon=True, facecolor="#FBF7F1", edgecolor="#C6A47E", fontsize=7.5)
    for txt in leg.get_texts():
        txt.set_color("#43291F")

    fig.tight_layout(pad=0.75)
    return fig


def render_probability_chart(sorted_probs: list[tuple[str, float]], predicted_key: str) -> alt.Chart:
    """Interactive Altair probability chart using each emotion's exact assigned pastel colour."""
    rows = []
    for emo, prob in sorted_probs:
        meta = EMOTION_META[emo]
        is_top = emo == predicted_key
        rows.append(
            {
                "Emotion": meta["label"],
                "Probability": prob * 100.0,
                "Label": f"{prob * 100.0:.1f}%" + ("  ★" if is_top else ""),
                "Color": meta["color"],
                "StrokeColor": "#2E1C16" if is_top else meta["color"],
                "StrokeWidth": 2.0 if is_top else 0.6,
                "Role": "Highest predicted" if is_top else "Other emotion",
            }
        )
    df = pd.DataFrame(rows)
    domain_labels = [EMOTION_META[e]["label"] for e in EMOTION_ORDER]
    range_colors = [EMOTION_META[e]["color"] for e in EMOTION_ORDER]
    max_val = min(max(float(df["Probability"].max()) * 1.20, 26.0), 110.0)

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, height=23)
        .encode(
            x=alt.X(
                "Probability:Q",
                scale=alt.Scale(domain=[0, max_val]),
                title="Predicted Probability (%)",
                axis=alt.Axis(
                    gridColor="#E5D9C8",
                    labelColor="#6E5242",
                    titleColor="#43291F",
                    labelFontSize=11,
                ),
            ),
            y=alt.Y(
                "Emotion:N",
                sort="-x",
                title=None,
                axis=alt.Axis(labelColor="#2E1C16", labelFontWeight="bold", labelFontSize=12),
            ),
            color=alt.Color(
                "Emotion:N",
                scale=alt.Scale(domain=domain_labels, range=range_colors),
                legend=None,
            ),
            stroke=alt.Stroke("StrokeColor:N", scale=None, legend=None),
            strokeWidth=alt.StrokeWidth("StrokeWidth:Q", scale=None, legend=None),
            tooltip=[
                alt.Tooltip("Emotion:N", title="Emotion"),
                alt.Tooltip("Probability:Q", title="Probability (%)", format=".2f"),
                alt.Tooltip("Role:N", title="Status"),
            ],
        )
    )

    text = (
        alt.Chart(df)
        .mark_text(align="left", baseline="middle", dx=7, fontSize=11, fontWeight=700, color="#2E1C16")
        .encode(
            x=alt.X("Probability:Q"),
            y=alt.Y("Emotion:N", sort="-x"),
            text=alt.Text("Label:N"),
        )
    )

    return (
        (bars + text)
        .properties(height=292)
        .configure(background="#FBF7F1")
        .configure_view(strokeWidth=0, fill="#FBF7F1")
        .configure_axis(domainColor="#C6A47E", tickColor="#C6A47E")
    )


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    defaults = {
        "intro_played": False,
        "reset_counter": 0,
        "active_audio_hash": None,
        "analysis_result": None,
        "analysis_error": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def reset_analysis() -> None:
    st.session_state["reset_counter"] += 1
    st.session_state["active_audio_hash"] = None
    st.session_state["analysis_result"] = None
    st.session_state["analysis_error"] = None


def replay_intro() -> None:
    st.session_state["intro_played"] = False


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
def main() -> None:
    init_session_state()
    inject_global_styles()

    feather_uri = load_asset_data_uri(str(FEATHER_PATH))

    if not st.session_state["intro_played"]:
        render_opening_screen()
        st.session_state["intro_played"] = True

    model_load_error: Optional[str] = None
    artifacts = None
    try:
        artifacts = get_cached_artifacts()
    except ModelArtifactError as exc:
        model_load_error = str(exc)
    except Exception as exc:
        model_load_error = f"Unexpected error loading model artifacts: {exc}"

    # Sidebar — refined editorial dossier
    with st.sidebar:
        render_html(
            """
            <div class="sb-brand">
                <div class="sb-brand-mark">REVELIO</div>
                <div class="sb-brand-sub">Reveal the emotion behind the words.</div>
            </div>
            """
        )

        if artifacts is not None:
            render_html(
                f"""
                <div class="sb-card">
                    <div class="sb-title">Active Model</div>
                    <strong>{artifacts.model_name}</strong><br/>
                    Feature set: <code>{artifacts.feature_set}</code><br/>
                    Sample rate: <code>{artifacts.cfg.sample_rate:,} Hz</code><br/>
                    Silence trim: <code>{artifacts.cfg.trim_top_db:.0f} dB</code> (+{int(artifacts.cfg.trim_collar_ms)} ms collar)<br/>
                    Config hash: <code>{artifacts.config_hash}</code>
                </div>
                """
            )
            render_html(
                """
                <div class="sb-card">
                    <div class="sb-title">Verified Performance</div>
                    <strong>Validation (Actors 17–20):</strong><br/>
                    Accuracy: <strong>45.42%</strong> · Macro-F1: <strong>0.4259</strong><br/><br/>
                    <strong>Test (Actors 21–24, locked once):</strong><br/>
                    Accuracy: <strong>49.58%</strong> · Macro-F1: <strong>0.4779</strong>
                </div>
                """
            )
        else:
            st.error("Model unavailable")

        render_html(
            """
            <div class="sb-card">
                <div class="sb-title">Emotion Palette</div>
                <div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:4px;">
                    """ + "".join(
                f'<span style="display:inline-flex;align-items:center;gap:4px;font-size:0.74rem;padding:2px 7px;border-radius:999px;background:#F5EFE6;border:1px solid rgba(152,115,79,0.22);">'
                f'{emotion_svg(e, 14)}{EMOTION_META[e]["label"]}</span>'
                for e in EMOTION_ORDER
            ) + """
                </div>
            </div>
            """
        )

        st.button(
            "↺ Replay Opening Animation",
            type="secondary",
            width="stretch",
            on_click=replay_intro,
        )
        st.caption("Trained on RAVDESS with a speaker-independent split.")

    # Main Application Header Bar (Left: Speech Emotion AI | Right: REVELIO + wand)
    render_html(
        f'<div class="rev-topbar">'
        f'<div class="rev-topbar-left">{header_audio_icon()}<span class="rev-topbar-title">Speech Emotion Recognition</span></div>'
        f'<div class="rev-topbar-right">{header_wand_icon()}<span class="rev-topbar-brand">REVELIO</span></div>'
        f'</div>'
    )

    # Editorial Hero Section with all 8 custom pastel emotion facial illustrations
    pills_html = "".join(
        f'<span class="rev-pill">{emotion_svg(e, 22)}{EMOTION_META[e]["label"]}</span>'
        for e in EMOTION_ORDER
    )
    hero_feather_img = (
        f'<div class="rev-hero-feather-wrap"><img class="rev-hero-feather" src="{feather_uri}" alt="Glowing white feather" /></div>'
        if feather_uri
        else ""
    )
    render_html(
        f'<div class="rev-hero">'
        f'<div class="rev-hero-content">'
        f'<div class="rev-kicker">Speech Emotion Recognition · RAVDESS Dataset</div>'
        f'<h1 class="rev-title">REVELIO</h1>'
        f'<p class="rev-tagline">Reveal the emotion behind the words.</p>'
        f'<p class="rev-desc">Upload a speech recording or capture live audio from your microphone to uncover vocal emotion probabilities across eight classes using our validated RBF-SVM acoustic pipeline.</p>'
        f'<div class="rev-pills">{pills_html}</div>'
        f'</div>'
        f'{hero_feather_img}'
        f'</div>'
    )

    if model_load_error:
        st.error(f"**Could not load the trained model.**\n\n{model_load_error}")
        st.stop()

    # Main 2-column workspace
    col_in, col_out = st.columns([1.02, 1.08], gap="large")

    audio_bytes: Optional[bytes] = None
    audio_label: Optional[str] = None
    rc = st.session_state["reset_counter"]

    with col_in:
        render_html(
            """
            <div class="sec-kicker">I · Acoustic Input</div>
            <div class="sec-title">Upload or Record Speech</div>
            """
        )

        tab_upload, tab_mic = st.tabs(["Upload WAV File", "Record Microphone"])

        with tab_upload:
            uploaded = st.file_uploader(
                "Choose a WAV speech recording (.wav)",
                type=["wav"],
                key=f"wav_uploader_{rc}",
                help="Mono or stereo WAV recordings up to 25 MB (at least 0.25 seconds of clear speech).",
            )
            if uploaded is not None:
                audio_bytes = uploaded.getvalue()
                audio_label = uploaded.name

        with tab_mic:
            if hasattr(st, "audio_input"):
                recorded = st.audio_input(
                    "Click the microphone icon to record a short speech sample",
                    key=f"mic_recorder_{rc}",
                )
                if recorded is not None:
                    audio_bytes = recorded.getvalue()
                    audio_label = "Microphone recording"
            else:
                st.info("Microphone recording is not supported in this version of Streamlit. Please upload a WAV file.")

        preview = None
        if audio_bytes is not None:
            audio_hash = hashlib.sha256(audio_bytes).hexdigest()
            if st.session_state["active_audio_hash"] != audio_hash:
                st.session_state["active_audio_hash"] = audio_hash
                st.session_state["analysis_result"] = None
                st.session_state["analysis_error"] = None

            try:
                preview = preview_wav_bytes(
                    audio_bytes,
                    model_path=DEFAULT_MODEL_PATH,
                    config_path=DEFAULT_CONFIG_PATH,
                )
            except InvalidAudioError as exc:
                st.error(f"**Invalid Audio:** {exc}")
                preview = None
            except Exception as exc:
                st.error(f"**Audio Processing Error:** {exc}")
                preview = None

        if preview is not None and audio_bytes is not None:
            st.markdown(f"**Selected:** `{audio_label}`")
            st.audio(audio_bytes, format="audio/wav")

            render_html(
                f"""
                <div class="meta-grid">
                    <div class="meta-box">
                        <div class="meta-k">Duration</div>
                        <div class="meta-v">{preview['original_duration_sec']:.2f} s</div>
                    </div>
                    <div class="meta-box">
                        <div class="meta-k">Sample Rate</div>
                        <div class="meta-v">{preview['original_sample_rate']:,} Hz</div>
                    </div>
                    <div class="meta-box">
                        <div class="meta-k">Channels</div>
                        <div class="meta-v">{'Mono' if preview['original_channels'] == 1 else f"{preview['original_channels']} ch"}</div>
                    </div>
                    <div class="meta-box">
                        <div class="meta-k">RMS Level</div>
                        <div class="meta-v">{preview['raw_rms']:.4f}</div>
                    </div>
                </div>
                """
            )

            fig = render_waveform_figure(
                waveform=preview["waveform"],
                sample_rate=preview["sample_rate"],
                trim_start_sec=preview["trim_start_sec"],
                trim_end_sec=preview["trim_end_sec"],
            )
            st.pyplot(fig, width="stretch")
            plt.close(fig)

            st.caption(
                f"Active speech detected after guarded silence trimming: "
                f"**{preview['trimmed_duration_sec']:.2f} s** "
                f"({preview['removed_silence_pct']:.1f}% leading/trailing silence removed)."
            )

            btn_analyze, btn_reset = st.columns([1.35, 1.0])
            with btn_analyze:
                analyze_clicked = st.button(
                    "Analyze Emotion",
                    type="primary",
                    width="stretch",
                )
            with btn_reset:
                st.button(
                    "Analyze Another",
                    type="secondary",
                    width="stretch",
                    on_click=reset_analysis,
                )

            if analyze_clicked:
                with st.spinner("Revealing vocal emotion patterns..."):
                    try:
                        res = predict_emotion_from_bytes(
                            audio_bytes,
                            model_path=DEFAULT_MODEL_PATH,
                            config_path=DEFAULT_CONFIG_PATH,
                            return_waveform=False,
                        )
                        st.session_state["analysis_result"] = res
                        st.session_state["analysis_error"] = None
                    except (InvalidAudioError, ModelArtifactError) as exc:
                        st.session_state["analysis_result"] = None
                        st.session_state["analysis_error"] = str(exc)
                    except Exception as exc:
                        st.session_state["analysis_result"] = None
                        st.session_state["analysis_error"] = f"Unexpected prediction error: {exc}"
        elif audio_bytes is None:
            render_html(
                """
                <div class="empty-card" style="padding:1.85rem 1.3rem;">
                    <div class="empty-glyph">✧</div>
                    <div class="empty-title">Awaiting a Voice</div>
                    <div class="empty-text">
                        Upload a clear speech <code>.wav</code> file or capture a recording with your microphone to inspect its waveform.
                    </div>
                </div>
                """
            )

    with col_out:
        render_html(
            """
            <div class="sec-kicker">II · Emotional Reading</div>
            <div class="sec-title">Emotion Probability Analysis</div>
            """
        )

        if st.session_state["analysis_error"]:
            st.error(f"**Prediction Failed:** {st.session_state['analysis_error']}")

        result = st.session_state["analysis_result"]
        if result is None:
            render_html(
                """
                <div class="empty-card">
                    <div class="empty-glyph">✦</div>
                    <div class="empty-title">Ready to Reveal</div>
                    <div class="empty-text">
                        Once your recording is loaded on the left, click <strong>Analyze Emotion</strong> to uncover the predicted emotion, confidence score, and probability distribution across all eight classes.
                    </div>
                </div>
                """
            )
        else:
            pred_key = result["predicted_emotion"]
            pred_meta = EMOTION_META[pred_key]
            conf_pct = result["confidence"] * 100.0
            sorted_probs = result["sorted_probabilities"]
            runner_up_key, runner_up_prob = sorted_probs[1]
            runner_up_meta = EMOTION_META[runner_up_key]
            ainfo = result["audio_info"]

            render_html(
                f'<div class="pred-hero" style="border-color:{pred_meta["color"]};">'
                f'<div class="pred-left">'
                f'<div class="pred-face-wrap" style="border:1.5px solid {pred_meta["color"]};">{emotion_svg(pred_key, 46)}</div>'
                f'<div>'
                f'<div class="pred-kicker">Predicted Emotion</div>'
                f'<div class="pred-emotion">{pred_meta["label"]}</div>'
                f'<div class="pred-runner">'
                f'<span>Runner-up:</span>{emotion_svg(runner_up_key, 17)}'
                f'<strong>{runner_up_meta["label"]}</strong> ({runner_up_prob*100:.1f}%) · '
                f'<span>{ainfo["valid_frames"]} valid frames analyzed</span>'
                f'</div>'
                f'</div>'
                f'</div>'
                f'<div class="pred-score">'
                f'<div class="pred-pct">{conf_pct:.1f}%</div>'
                f'<div class="pred-pct-label">Probability</div>'
                f'</div>'
                f'</div>'
            )

            st.markdown("**Probability Distribution**")
            chart = render_probability_chart(sorted_probs, pred_key)
            st.altair_chart(chart, width="stretch")

            st.markdown("**All Emotion Scores**")
            cards_html = []
            for emo, prob in sorted_probs:
                meta = EMOTION_META[emo]
                is_top = emo == pred_key
                pct = float(prob) * 100.0
                width_pct = min(max(pct, 0.0), 100.0)
                card_cls = "score-card score-card-top" if is_top else "score-card"
                badge = '<span class="score-top-badge">Top</span>' if is_top else ""
                cards_html.append(
                    f'<div class="{card_cls}" style="border-left:4px solid {meta["color"]};">'
                    f'<div class="score-head">'
                    f'<div class="score-ident">{emotion_svg(emo, 30)}<span class="score-name">{meta["label"]}{badge}</span></div>'
                    f'<span class="score-pct">{pct:.1f}%</span>'
                    f'</div>'
                    f'<div class="score-track"><div class="score-fill" style="width:{width_pct:.1f}%;background:{meta["color"]};"></div></div>'
                    f'</div>'
                )
            render_html(f'<div class="scores-grid">{"".join(cards_html)}</div>')

            if ainfo.get("truncated"):
                st.warning(
                    f"This recording exceeded {artifacts.cfg.max_duration_sec:.1f}s and was center-cropped to "
                    f"{ainfo['max_frames']} frames for model compatibility."
                )
            if ainfo.get("fallback_used"):
                st.info(
                    f"Silence trimming safeguard activated ({ainfo['fallback_reason']}). "
                    f"Audio was preserved conservatively."
                )

            st.button(
                "Analyze Another Recording",
                type="secondary",
                width="stretch",
                key="reset_bottom_btn",
                on_click=reset_analysis,
            )

    # Experimental Disclaimer
    render_html(
        """
        <div class="rev-disclaimer">
            <strong>Experimental Disclaimer:</strong> REVELIO is an experimental machine learning demonstration trained
            on acted speech from the RAVDESS dataset. Predictions reflect acoustic pattern similarity —
            <strong>not</strong> a person's actual feelings, intent, honesty, or mental health. Do not use these
            results for clinical, hiring, legal, or high-stakes decisions.
        </div>
        """
    )


if __name__ == "__main__":
    main()
