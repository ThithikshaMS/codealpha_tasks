"""HealthPulse ML design system — unified tokens, accessible controls, motion & SVG.

Built strictly with injected CSS, inline SVG, and supported Streamlit components
(zero ``<script>`` hacks or custom iframes).

Palette tokens:
- Navy:        #143A6B  (primary buttons, active tab, headings)
- Blue:        #2F7FD1  (links, focus rings, progress; #1F5FA6 for AA small text)
- Teal:        #13A38B  (completed states ONLY; #0B6B5B for AA small text)
- Background:  #F6F9FD
- Cards:       #FFFFFF
- Borders:     #DCE6F2
- Text:        #172B4D
- Muted Text:  #5B6B85
- Disease accents (icons & progress ONLY, never used to judge results):
    * Heart Disease: #C84B7A
    * Diabetes:      #B96A1E
    * Breast Cancer: #6D54B5
"""

from html import escape
import math
from pathlib import Path
import re
from typing import Dict, List, Mapping, Optional

import streamlit as st

from app_components.state import NAV_PAGES, navigate_to


ASSETS_DIR = Path(__file__).resolve().parent / "assets"
CADUCEUS_SVG_PATH = ASSETS_DIR / "caduceus_navy.svg"
CADUCEUS_PNG_PATH = ASSETS_DIR / "caduceus_navy.png"


def _load_caduceus_markup() -> str:
    """Read the vectorized Caduceus SVG once and return compact inline markup."""
    if not CADUCEUS_SVG_PATH.exists():
        return ""
    raw = CADUCEUS_SVG_PATH.read_text(encoding="utf-8")
    return re.sub(r"\s+", " ", raw).strip()


_CADUCEUS_SVG_RAW = _load_caduceus_markup()


def caduceus_svg(size: int = 34, color: str = "#143A6B", animate: bool = False) -> str:
    """Return the solid-navy Caduceus vector logo sized consistently."""
    if not _CADUCEUS_SVG_RAW:
        return ""
    svg = _CADUCEUS_SVG_RAW.replace('fill="#123B70"', f'fill="{color}"')
    svg = svg.replace(
        "<svg ",
        f'<svg width="{size}" height="{int(round(size * 508 / 536))}" '
        f'style="display:block;width:{size}px;height:auto;flex-shrink:0;" ',
        1,
    )
    cls = "hp-caduceus-wrap hp-logo-enter" if animate else "hp-caduceus-wrap"
    return f'<span class="{cls}">{svg}</span>'


# ---------------------------------------------------------------------------
# Unified 2px stroke line-icon set (Lucide-compatible geometry)
# ---------------------------------------------------------------------------

SVG_ICONS: Dict[str, str] = {
    "pulse": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>'
    ),
    "heart": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2'
        '-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/></svg>'
    ),
    "droplet": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z"/></svg>'
    ),
    "microscope": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M6 18h8"/><path d="M3 22h18"/><path d="M14 22a7 7 0 1 0 0-14h-1"/>'
        '<path d="M9 14h2"/><path d="M9 12a2 2 0 0 1-2-2V6h6v4a2 2 0 0 1-2 2Z"/>'
        '<path d="M12 6V3a1 1 0 0 0-1-1H9a1 1 0 0 0-1 1v3"/></svg>'
    ),
    "user": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="8" r="4"/><path d="M20 21a8 8 0 0 0-16 0"/></svg>'
    ),
    "shield": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '<path d="m9 12 2 2 4-4"/></svg>'
    ),
    "chart": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>'
    ),
    "clipboard": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="8" y="2" width="8" height="4" rx="1"/>'
        '<path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/>'
        '<path d="M9 12h6"/><path d="M9 16h4"/></svg>'
    ),
    "trending_up": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="m22 7-8.5 8.5-5-5L2 17"/><path d="M16 7h6v6"/></svg>'
    ),
    "trending_down": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="m22 17-8.5-8.5-5 5L2 7"/><path d="M16 17h6v-6"/></svg>'
    ),
    "layers": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/>'
        '<path d="m22 12.5-8.58 3.91a2 2 0 0 1-1.66 0L2 12.5"/>'
        '<path d="m22 17.5-8.58 3.91a2 2 0 0 1-1.66 0L2 17.5"/></svg>'
    ),
    "check": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M20 6 9 17l-5-5"/></svg>'
    ),
}

NAV_SHORT_LABELS: Dict[str, str] = {
    "Home / Introduction": "Home",
    "Patient Information": "Patient Info",
    "Disease Assessment": "Assessment",
    "Results Dashboard": "Results",
}

NAV_MATERIAL_ICONS: Dict[str, str] = {
    "Home / Introduction": ":material/home:",
    "Patient Information": ":material/person:",
    "Disease Assessment": ":material/assignment:",
    "Results Dashboard": ":material/analytics:",
}

# Maps disease_key -> icon box CSS class & SVG icon name
DISEASE_ICON_MAP: Dict[str, tuple[str, str]] = {
    "heart_disease": ("heart", "dp-icon-box heart"),
    "diabetes": ("droplet", "dp-icon-box diabetes"),
    "breast_cancer": ("microscope", "dp-icon-box bc"),
}

DISEASE_ACCENT_HEX: Dict[str, str] = {
    "heart_disease": "#C84B7A",
    "diabetes": "#B96A1E",
    "breast_cancer": "#6D54B5",
}


def icon_svg(name: str, size: int = 18, color: str = "currentColor") -> str:
    """Return an inline 2px line SVG icon."""
    raw = SVG_ICONS.get(name, SVG_ICONS["pulse"])
    return (
        f'<span style="display:inline-flex;align-items:center;justify-content:center;'
        f'width:{size}px;height:{size}px;color:{color};flex-shrink:0;">{raw}</span>'
    )


def heartbeat_line_svg() -> str:
    """Subtle once-drawing heartbeat-line SVG for the Home hero (only decorative element)."""
    return (
        '<svg class="hp-ecg-svg" viewBox="0 0 360 44" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<path class="hp-ecg-track" '
        'd="M 0 24 L 84 24 L 102 24 L 114 8 L 128 38 L 142 12 L 154 24 L 210 24 '
        'L 222 16 L 232 24 L 360 24" '
        'stroke="#DCE6F2" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path class="hp-ecg-draw" '
        'd="M 0 24 L 84 24 L 102 24 L 114 8 L 128 38 L 142 12 L 154 24 L 210 24 '
        'L 222 16 L 232 24 L 360 24" '
        'stroke="#2F7FD1" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


def progress_ring_svg(
    done: int,
    total: int,
    size: int = 74,
    accent: str = "#2F7FD1",
    label: str = "Overall",
) -> str:
    """Pure inline SVG progress ring filling smoothly with stroke-dashoffset."""
    pct = (done / total) if total > 0 else 0.0
    pct = max(0.0, min(1.0, pct))
    stroke_w = 6
    radius = (size - stroke_w) / 2.0
    circumference = 2.0 * math.pi * radius
    dashoffset = circumference * (1.0 - pct)
    ring_color = "#13A38B" if pct >= 1.0 else accent
    text_color = "#0B6B5B" if pct >= 1.0 else "#143A6B"
    pct_int = int(round(pct * 100))

    return (
        f'<div class="hp-ring-wrap">'
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" role="img" '
        f'aria-label="{escape(label)} progress {pct_int}%">'
        f'<circle cx="{size / 2:.1f}" cy="{size / 2:.1f}" r="{radius:.2f}" '
        f'fill="none" stroke="#DCE6F2" stroke-width="{stroke_w}"/>'
        f'<circle class="hp-ring-arc" cx="{size / 2:.1f}" cy="{size / 2:.1f}" r="{radius:.2f}" '
        f'fill="none" stroke="{ring_color}" stroke-width="{stroke_w}" stroke-linecap="round" '
        f'stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{dashoffset:.2f}" '
        f'transform="rotate(-90 {size / 2:.1f} {size / 2:.1f})"/>'
        f'<text x="50%" y="50%" dominant-baseline="central" text-anchor="middle" '
        f'font-size="14" font-weight="800" fill="{text_color}" '
        f'font-family="Plus Jakarta Sans, sans-serif">{pct_int}%</text>'
        f'</svg>'
        f'<div class="hp-ring-meta">'
        f'<div class="hp-ring-label">{escape(label)}</div>'
        f'<div class="hp-ring-count">{done} of {total} fields</div>'
        f'</div>'
        f'</div>'
    )


def sample_chart_preview_svg() -> str:
    """Faded sample chart preview for the empty Results state (clearly labelled)."""
    return (
        '<div class="hp-sample-preview">'
        '<div class="hp-sample-pill">Sample preview &mdash; not patient data</div>'
        '<div class="hp-sample-grid">'
        '<div class="hp-sample-card">'
        '<div class="hp-sample-card-title">Comparison Chart</div>'
        '<svg viewBox="0 0 260 92" width="100%" aria-hidden="true">'
        '<rect x="64" y="10" width="180" height="14" rx="7" fill="#E8EEF6"/>'
        '<rect x="64" y="10" width="96" height="14" rx="7" fill="#2F7FD1" opacity="0.42"/>'
        '<line x1="154" y1="6" x2="154" y2="28" stroke="#143A6B" stroke-width="1.5" stroke-dasharray="3,2" opacity="0.35"/>'
        '<text x="4" y="21" font-size="10" fill="#5B6B85" font-family="Plus Jakarta Sans, sans-serif">Heart</text>'
        '<rect x="64" y="38" width="180" height="14" rx="7" fill="#E8EEF6"/>'
        '<rect x="64" y="38" width="128" height="14" rx="7" fill="#143A6B" opacity="0.35"/>'
        '<line x1="118" y1="34" x2="118" y2="56" stroke="#143A6B" stroke-width="1.5" stroke-dasharray="3,2" opacity="0.35"/>'
        '<text x="4" y="49" font-size="10" fill="#5B6B85" font-family="Plus Jakarta Sans, sans-serif">Diabetes</text>'
        '<rect x="64" y="66" width="180" height="14" rx="7" fill="#E8EEF6"/>'
        '<rect x="64" y="66" width="60" height="14" rx="7" fill="#2F7FD1" opacity="0.36"/>'
        '<line x1="154" y1="62" x2="154" y2="84" stroke="#143A6B" stroke-width="1.5" stroke-dasharray="3,2" opacity="0.35"/>'
        '<text x="4" y="77" font-size="10" fill="#5B6B85" font-family="Plus Jakarta Sans, sans-serif">Breast C.</text>'
        '</svg>'
        '</div>'
        '<div class="hp-sample-card">'
        '<div class="hp-sample-card-title">Individual Donuts</div>'
        '<svg viewBox="0 0 210 92" width="100%" aria-hidden="true">'
        '<circle cx="42" cy="46" r="26" fill="none" stroke="#E8EEF6" stroke-width="9"/>'
        '<circle cx="42" cy="46" r="26" fill="none" stroke="#2F7FD1" stroke-width="9" stroke-dasharray="74 163" stroke-linecap="round" opacity="0.42" transform="rotate(-90 42 46)"/>'
        '<circle cx="105" cy="46" r="26" fill="none" stroke="#E8EEF6" stroke-width="9"/>'
        '<circle cx="105" cy="46" r="26" fill="none" stroke="#143A6B" stroke-width="9" stroke-dasharray="102 163" stroke-linecap="round" opacity="0.35" transform="rotate(-90 105 46)"/>'
        '<circle cx="168" cy="46" r="26" fill="none" stroke="#E8EEF6" stroke-width="9"/>'
        '<circle cx="168" cy="46" r="26" fill="none" stroke="#2F7FD1" stroke-width="9" stroke-dasharray="52 163" stroke-linecap="round" opacity="0.38" transform="rotate(-90 168 46)"/>'
        '<text x="42" y="88" font-size="9" text-anchor="middle" fill="#5B6B85" font-family="Plus Jakarta Sans, sans-serif">Heart</text>'
        '<text x="105" y="88" font-size="9" text-anchor="middle" fill="#5B6B85" font-family="Plus Jakarta Sans, sans-serif">Diabetes</text>'
        '<text x="168" y="88" font-size="9" text-anchor="middle" fill="#5B6B85" font-family="Plus Jakarta Sans, sans-serif">Breast C.</text>'
        '</svg>'
        '</div>'
        '</div>'
        '</div>'
    )


def render_status_badge(done: int, total: int) -> str:
    """Return a clean Not Started -> In Progress -> Done transition badge."""
    if done <= 0:
        return render_badge_html("Not Started", "not_started", dot=True)
    if done >= total:
        return render_badge_html("Done", "done", dot=True)
    return render_badge_html("In Progress", "in_progress", dot=True)


# ---------------------------------------------------------------------------
# Global CSS — Unified Design Tokens, Accessible States & Refined Motion
# ---------------------------------------------------------------------------

GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
  /* Core Palette Tokens */
  --hp-navy: #143A6B;
  --hp-navy-hover: #0E2B52;
  --hp-blue: #2F7FD1;
  --hp-blue-text: #1F5FA6;     /* AA-safe blue for small text links on white (6.47:1) */
  --hp-teal: #13A38B;          /* Completed states ONLY (graphics/rings/dots) */
  --hp-teal-text: #0B6B5B;     /* AA-safe teal for text on #E6F6F3 (5.76:1) */
  --hp-teal-soft: #E6F6F3;
  --hp-bg: #F6F9FD;
  --hp-card: #FFFFFF;
  --hp-border: #DCE6F2;
  --hp-text: #172B4D;
  --hp-muted: #5B6B85;
  --hp-disabled-bg: #EDF2F8;
  --hp-disabled-text: #5B6B85; /* 4.80:1 on #EDF2F8 */
  --hp-blue-soft: #EAF3FC;

  /* Disease Accents (icons & progress bars ONLY — never used to judge results) */
  --hp-heart: #C84B7A;
  --hp-heart-soft: #FCEEF4;
  --hp-diabetes: #B96A1E;
  --hp-diabetes-soft: #FDF3E7;
  --hp-bc: #6D54B5;
  --hp-bc-soft: #F1EDFA;

  /* Elevation & Shape */
  --hp-radius-card: 18px;
  --hp-radius-control: 12px;
  --hp-shadow: 0 2px 10px rgba(20, 58, 107, 0.045), 0 1px 2px rgba(20, 58, 107, 0.03);
  --hp-shadow-hover: 0 8px 24px rgba(20, 58, 107, 0.09), 0 2px 6px rgba(20, 58, 107, 0.04);
  --hp-focus-ring: 0 0 0 3px rgba(47, 127, 209, 0.28);

  /* Motion Timing (150-250ms interactions, up to 700ms charts, ease-out) */
  --hp-ease: cubic-bezier(0.22, 1, 0.36, 1);
  --hp-fast: 180ms;
  --hp-med: 240ms;
  --hp-chart: 620ms;
}

/* ---- Motion Keyframes (draw/enter once — zero looping or bouncing) ---- */
@keyframes hpPageFade {
  from {
    opacity: 0;
    transform: translateY(6px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

@keyframes hpChartEnter {
  from {
    opacity: 0;
    transform: translateY(8px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

@keyframes hpEcgDraw {
  from {
    stroke-dashoffset: 480;
  }
  to {
    stroke-dashoffset: 0;
  }
}

@keyframes hpBadgePop {
  from {
    opacity: 0.4;
    transform: scale(0.96);
  }
  to {
    opacity: 1;
    transform: scale(1);
  }
}

/* ---- Base Typography & Surface ---- */
html, body, [class*="css"], .stApp {
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
  color: var(--hp-text);
}
.stApp {
  background: var(--hp-bg) !important;
}

/* Links meet WCAG AA */
a {
  color: var(--hp-blue-text) !important;
  transition: color var(--hp-fast) ease-out;
}
a:hover {
  color: var(--hp-navy) !important;
}
a:focus-visible {
  outline: 2px solid var(--hp-blue) !important;
  outline-offset: 2px !important;
  border-radius: 4px;
}

/* Hide Streamlit chrome & automatic heading anchor/chain-link icons globally */
#MainMenu, footer, .stDeployButton, [data-testid="stAppDeployButton"] {
  display: none !important;
}
[data-testid="stHeaderActionElements"],
.stMarkdown a.header-anchor,
h1 a[href^="#"],
h2 a[href^="#"],
h3 a[href^="#"],
h4 a[href^="#"],
h5 a[href^="#"],
h6 a[href^="#"] {
  display: none !important;
  visibility: hidden !important;
  pointer-events: none !important;
}
header[data-testid="stHeader"] {
  background: transparent !important;
  height: 1.6rem !important;
}

/* Main layout spans full width because sidebar is a fixed overlay drawer */
.block-container {
  max-width: 1360px !important;
  padding-top: 0.65rem !important;
  padding-bottom: 2.8rem !important;
  padding-left: 2.25rem !important;
  padding-right: 1.75rem !important;
}
[data-testid="stAppViewContainer"] > section[data-testid="stMain"],
[data-testid="stMain"] {
  margin-left: 0 !important;
  width: 100% !important;
  max-width: 100% !important;
}

/* Short page fade wrapper */
.hp-page-fade {
  animation: hpPageFade var(--hp-med) ease-out both;
}

/* Hide Streamlit default sidebar collapse chrome */
[data-testid="stSidebarCollapseButton"],
[data-testid="collapsedControl"],
[data-testid="stSidebarResizeHandle"],
[data-testid="stSidebarHeader"] {
  display: none !important;
}

/* ---- Hidden Hover-Reveal Left Overlay Drawer ---- */
section[data-testid="stSidebar"] {
  position: fixed !important;
  top: 0 !important;
  left: 0 !important;
  bottom: 0 !important;
  height: 100vh !important;
  width: 262px !important;
  min-width: 262px !important;
  max-width: 262px !important;
  margin-left: 0 !important;
  background: var(--hp-card) !important;
  border-right: 1px solid var(--hp-border) !important;
  box-shadow: none !important;
  z-index: 999950 !important;
  overflow: visible !important;
  transform: translateX(calc(-100% + 12px)) !important;
  transition: transform var(--hp-med) var(--hp-ease), box-shadow var(--hp-med) ease-out !important;
}
section[data-testid="stSidebar"]::before {
  content: "";
  position: absolute;
  top: 0;
  right: -14px;
  width: 26px;
  height: 100%;
  background: transparent;
  pointer-events: auto;
  z-index: 2;
}
section[data-testid="stSidebar"]::after {
  content: "›";
  position: absolute;
  top: 50%;
  right: -10px;
  transform: translateY(-50%);
  width: 18px;
  height: 68px;
  border-radius: 0 12px 12px 0;
  background: var(--hp-navy);
  color: #FFFFFF;
  font-size: 16px;
  font-weight: 700;
  line-height: 68px;
  text-align: center;
  box-shadow: 4px 0 14px rgba(20, 58, 107, 0.20);
  cursor: pointer;
  transition: opacity var(--hp-fast) ease-out, background-color var(--hp-fast) ease-out;
  pointer-events: auto;
  z-index: 3;
}
section[data-testid="stSidebar"]:hover,
section[data-testid="stSidebar"]:focus-within {
  transform: translateX(0) !important;
  box-shadow: 16px 0 42px rgba(20, 58, 107, 0.14) !important;
}
section[data-testid="stSidebar"]:hover::after,
section[data-testid="stSidebar"]:focus-within::after {
  opacity: 0;
  pointer-events: none;
}
section[data-testid="stSidebar"] > div:first-child {
  padding-top: 1.25rem !important;
  height: 100vh !important;
  overflow-y: auto !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  overflow-y: auto !important;
  height: 100% !important;
  padding-left: 1rem !important;
  padding-right: 1rem !important;
}
section[data-testid="stSidebar"] .stButton button {
  justify-content: flex-start !important;
}
.st-key-drawer_close_btn button {
  padding: 0.28rem 0.55rem !important;
  min-height: 32px !important;
  height: 32px !important;
  border-radius: 10px !important;
  font-size: 0.78rem !important;
  justify-content: center !important;
}

/* ---- Top Navigation Pill Bar ---- */
.st-key-top_nav_pill_shell {
  background: var(--hp-card) !important;
  border: 1px solid var(--hp-border) !important;
  border-radius: 999px !important;
  padding: 5px 6px !important;
  box-shadow: var(--hp-shadow) !important;
}
.st-key-top_nav_pill_shell [data-testid="stHorizontalBlock"] {
  gap: 0.25rem !important;
  align-items: center !important;
}
.st-key-top_nav_pill_shell .stButton button {
  border-radius: 999px !important;
  height: 38px !important;
  min-height: 38px !important;
  padding: 0 0.75rem !important;
  font-size: 0.84rem !important;
  font-weight: 600 !important;
  white-space: nowrap !important;
  border: 1px solid transparent !important;
  box-shadow: none !important;
  transition: background-color var(--hp-med) ease-out, color var(--hp-fast) ease-out,
              transform var(--hp-fast) ease-out, box-shadow var(--hp-med) ease-out !important;
}
.st-key-top_nav_pill_shell .stButton button[kind="primary"] {
  background: var(--hp-navy) !important;
  color: #FFFFFF !important;
  border-color: var(--hp-navy) !important;
  box-shadow: 0 4px 12px rgba(20, 58, 107, 0.22) !important;
}
.st-key-top_nav_pill_shell .stButton button[kind="secondary"] {
  background: transparent !important;
  color: var(--hp-muted) !important;
}
.st-key-top_nav_pill_shell .stButton button[kind="secondary"]:hover {
  background: var(--hp-blue-soft) !important;
  color: var(--hp-navy) !important;
  transform: translateY(-1px) !important;
}

/* ---- Unified Button System: Primary, Secondary, Disabled ---- */
.stButton button {
  min-height: 44px !important;
  height: 44px !important;
  border-radius: var(--hp-radius-control) !important;
  font-size: 0.88rem !important;
  font-weight: 600 !important;
  letter-spacing: -0.01em !important;
  padding: 0 1.15rem !important;
  transition: transform var(--hp-fast) ease-out, box-shadow var(--hp-fast) ease-out,
              background-color var(--hp-fast) ease-out, border-color var(--hp-fast) ease-out,
              color var(--hp-fast) ease-out !important;
}

/* Primary button */
.stButton button[kind="primary"] {
  background: var(--hp-navy) !important;
  border: 1px solid var(--hp-navy) !important;
  color: #FFFFFF !important;
  box-shadow: 0 3px 10px rgba(20, 58, 107, 0.18) !important;
}
.stButton button[kind="primary"]:hover:not(:disabled) {
  background: var(--hp-navy-hover) !important;
  border-color: var(--hp-navy-hover) !important;
  transform: translateY(-1px) !important;
  box-shadow: 0 8px 20px rgba(20, 58, 107, 0.26) !important;
}
.stButton button[kind="primary"]:active:not(:disabled) {
  transform: scale(0.98) !important;
  box-shadow: 0 2px 6px rgba(20, 58, 107, 0.20) !important;
}

/* Secondary button */
.stButton button[kind="secondary"] {
  background: var(--hp-card) !important;
  border: 1px solid var(--hp-border) !important;
  color: var(--hp-navy) !important;
  box-shadow: 0 1px 4px rgba(20, 58, 107, 0.04) !important;
}
.stButton button[kind="secondary"]:hover:not(:disabled) {
  background: var(--hp-blue-soft) !important;
  border-color: var(--hp-blue) !important;
  color: var(--hp-navy) !important;
  transform: translateY(-1px) !important;
  box-shadow: 0 6px 16px rgba(20, 58, 107, 0.10) !important;
}
.stButton button[kind="secondary"]:active:not(:disabled) {
  transform: scale(0.98) !important;
  box-shadow: 0 1px 3px rgba(20, 58, 107, 0.06) !important;
}

/* Disabled button (one uniform accessible style) */
.stButton button:disabled,
.stButton button[disabled] {
  background: var(--hp-disabled-bg) !important;
  border: 1px solid var(--hp-border) !important;
  color: var(--hp-disabled-text) !important;
  box-shadow: none !important;
  transform: none !important;
  cursor: not-allowed !important;
  opacity: 0.92 !important;
}

/* Visible keyboard focus ring on ALL interactive controls */
.stButton button:focus-visible,
[data-baseweb="tab"]:focus-visible,
[data-testid="stExpander"] summary:focus-visible,
[data-testid="stCheckbox"] input:focus-visible + div,
input:focus-visible,
select:focus-visible,
textarea:focus-visible {
  outline: 2px solid var(--hp-blue) !important;
  outline-offset: 2px !important;
  box-shadow: var(--hp-focus-ring) !important;
}

/* ---- Unified Inputs & Dropdowns (matching 44px height & 12px radius) ---- */
.stNumberInput [data-baseweb="input"],
.stTextInput [data-baseweb="input"],
div[data-baseweb="select"] > div {
  min-height: 44px !important;
  height: 44px !important;
  border-radius: var(--hp-radius-control) !important;
  border: 1px solid var(--hp-border) !important;
  background: var(--hp-card) !important;
  transition: border-color var(--hp-fast) ease-out, box-shadow var(--hp-fast) ease-out !important;
}
.stNumberInput [data-baseweb="input"]:hover,
.stTextInput [data-baseweb="input"]:hover,
div[data-baseweb="select"] > div:hover {
  border-color: rgba(47, 127, 209, 0.55) !important;
}
.stNumberInput [data-baseweb="input"]:focus-within,
.stTextInput [data-baseweb="input"]:focus-within,
div[data-baseweb="select"] > div:focus-within {
  border-color: var(--hp-blue) !important;
  box-shadow: var(--hp-focus-ring) !important;
}
.stNumberInput input,
.stTextInput input {
  height: 42px !important;
  color: var(--hp-text) !important;
  font-weight: 500 !important;
  background: transparent !important;
}
.stNumberInput input::placeholder,
.stTextInput input::placeholder {
  color: var(--hp-muted) !important;
  opacity: 0.78 !important;
}
.stNumberInput [data-testid="stWidgetLabel"] p,
.stTextInput [data-testid="stWidgetLabel"] p,
.stSelectbox [data-testid="stWidgetLabel"] p {
  font-size: 0.84rem !important;
  font-weight: 600 !important;
  color: var(--hp-text) !important;
  margin-bottom: 0.2rem !important;
}

/* ---- Cards ---- */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--hp-card) !important;
  border: 1px solid var(--hp-border) !important;
  border-radius: var(--hp-radius-card) !important;
  box-shadow: var(--hp-shadow) !important;
  padding: 1.15rem 1.25rem !important;
  animation: hpPageFade var(--hp-med) ease-out both !important;
  transition: box-shadow var(--hp-fast) ease-out, border-color var(--hp-fast) ease-out !important;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
  box-shadow: var(--hp-shadow-hover) !important;
  border-color: rgba(47, 127, 209, 0.36) !important;
}

/* Chart entrance animation (up to 700ms ease-out) */
[data-testid="stVegaLiteChart"],
[data-testid="stArrowVegaLiteChart"] {
  animation: hpChartEnter var(--hp-chart) ease-out both !important;
}

/* ---- Assessment Tabs ---- */
.stTabs [data-baseweb="tab-list"] {
  background: var(--hp-card) !important;
  border: 1px solid var(--hp-border) !important;
  border-radius: 14px !important;
  padding: 4px !important;
  gap: 5px !important;
  margin-bottom: 0.75rem !important;
}
.stTabs [data-baseweb="tab"] {
  border-radius: 10px !important;
  padding: 0.5rem 1.05rem !important;
  font-weight: 600 !important;
  font-size: 0.89rem !important;
  color: var(--hp-muted) !important;
  border: none !important;
  transition: background-color var(--hp-med) ease-out, color var(--hp-fast) ease-out !important;
}
.stTabs [data-baseweb="tab"]:hover {
  background: var(--hp-blue-soft) !important;
  color: var(--hp-navy) !important;
}
.stTabs [aria-selected="true"] {
  background: var(--hp-navy) !important;
  color: #FFFFFF !important;
  font-weight: 700 !important;
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
  display: none !important;
}

/* ---- Expanders & DataFrames ---- */
[data-testid="stExpander"] {
  background: var(--hp-card) !important;
  border: 1px solid var(--hp-border) !important;
  border-radius: 14px !important;
  overflow: hidden !important;
}
[data-testid="stExpander"] details summary {
  font-weight: 600 !important;
  color: var(--hp-navy) !important;
  padding: 0.72rem 1rem !important;
}
[data-testid="stDataFrame"] {
  border-radius: 12px !important;
  overflow: hidden !important;
  border: 1px solid var(--hp-border) !important;
}

/* ---- Brand & Custom Components ---- */
.hp-caduceus-wrap {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  line-height: 0;
}
.hp-logo-enter {
  animation: hpPageFade 320ms ease-out both;
}

.dp-brand {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 2px 0;
}
.dp-brand-logo-box {
  width: 42px;
  height: 42px;
  border-radius: 12px;
  background: var(--hp-blue-soft);
  border: 1px solid var(--hp-border);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.dp-brand-name {
  font-size: 1.04rem;
  font-weight: 800;
  color: var(--hp-navy);
  letter-spacing: -0.02em;
  line-height: 1.1;
}
.dp-brand-sub {
  font-size: 0.69rem;
  font-weight: 600;
  color: var(--hp-muted);
}

.dp-patient-chip {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: 9px;
  background: var(--hp-card);
  border: 1px solid var(--hp-border);
  border-radius: 999px;
  padding: 5px 13px 5px 6px;
  margin-left: auto;
  width: fit-content;
  box-shadow: var(--hp-shadow);
}
.dp-avatar {
  width: 32px;
  height: 32px;
  border-radius: 50%;
  background: var(--hp-blue-soft);
  color: var(--hp-navy);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.dp-chip-title {
  font-size: 0.8rem;
  font-weight: 700;
  color: var(--hp-text);
  line-height: 1.15;
  white-space: nowrap;
}
.dp-chip-sub {
  font-size: 0.69rem;
  color: var(--hp-muted);
  font-weight: 500;
  white-space: nowrap;
}

.dp-hero-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 16px;
  margin: 0.5rem 0 0.95rem 0;
  animation: hpPageFade var(--hp-med) ease-out both;
}
.dp-hero-title {
  font-size: 1.98rem;
  font-weight: 800;
  color: var(--hp-navy);
  letter-spacing: -0.03em;
  line-height: 1.12;
  margin: 0;
}
.dp-hero-sub {
  font-size: 0.94rem;
  color: var(--hp-muted);
  margin: 5px 0 0 0;
  font-weight: 500;
}

/* Home Hero with once-drawing heartbeat line */
.dp-welcome-panel {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 20px;
  background: var(--hp-card);
  border: 1px solid var(--hp-border);
  border-radius: 20px;
  padding: 1.5rem 1.75rem;
  box-shadow: var(--hp-shadow);
  margin: 0.45rem 0 0.95rem 0;
  animation: hpPageFade var(--hp-med) ease-out both;
}
.dp-welcome-left {
  display: flex;
  align-items: center;
  gap: 18px;
  max-width: 720px;
}
.dp-welcome-emblem {
  width: 76px;
  height: 76px;
  border-radius: 20px;
  background: var(--hp-blue-soft);
  border: 1px solid var(--hp-border);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.hp-ecg-svg {
  width: 240px;
  max-width: 100%;
  height: 30px;
  display: block;
  margin-top: 8px;
}
.hp-ecg-draw {
  stroke-dasharray: 480;
  stroke-dashoffset: 0;
  animation: hpEcgDraw 700ms ease-out both;
}

/* Inline SVG Progress Ring */
.hp-ring-wrap {
  display: flex;
  align-items: center;
  gap: 14px;
}
.hp-ring-arc {
  transition: stroke-dashoffset 550ms ease-out, stroke 240ms ease-out;
}
.hp-ring-label {
  font-size: 0.88rem;
  font-weight: 700;
  color: var(--hp-navy);
}
.hp-ring-count {
  font-size: 0.78rem;
  color: var(--hp-muted);
  margin-top: 2px;
}

/* KPI Pills */
.dp-kpi-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
}
.dp-kpi-pill {
  display: flex;
  align-items: center;
  gap: 9px;
  background: var(--hp-card);
  border: 1px solid var(--hp-border);
  border-radius: 999px;
  padding: 6px 14px 6px 7px;
}
.dp-kpi-circle {
  width: 32px;
  height: 32px;
  border-radius: 50%;
  background: var(--hp-blue-soft);
  color: var(--hp-navy);
  display: flex;
  align-items: center;
  justify-content: center;
}
.dp-kpi-circle.blue { background: var(--hp-blue-soft); color: var(--hp-blue); }
.dp-kpi-circle.teal { background: var(--hp-teal-soft); color: var(--hp-teal-text); }
.dp-kpi-val {
  font-size: 0.92rem;
  font-weight: 800;
  color: var(--hp-text);
  line-height: 1.05;
}
.dp-kpi-lbl {
  font-size: 0.69rem;
  font-weight: 600;
  color: var(--hp-muted);
}

/* Spotlight Navy Card (no looping effects) */
.dp-spotlight-card {
  background: var(--hp-navy);
  border-radius: var(--hp-radius-card);
  padding: 1.35rem 1.4rem;
  color: #FFFFFF;
  box-shadow: var(--hp-shadow);
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  min-height: 215px;
  animation: hpPageFade var(--hp-med) ease-out both;
  transition: transform var(--hp-fast) ease-out, box-shadow var(--hp-fast) ease-out;
}
.dp-spotlight-card:hover {
  transform: translateY(-2px);
  box-shadow: var(--hp-shadow-hover);
}
.dp-spotlight-kicker {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 0.76rem;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: #CDE2F8;
  margin-bottom: 0.55rem;
}
.dp-spotlight-big {
  font-size: 2.25rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  line-height: 1.05;
  color: #FFFFFF;
}
.dp-spotlight-sub {
  font-size: 0.83rem;
  color: #E3EFFB;
  margin-top: 0.35rem;
  line-height: 1.42;
}
.dp-mini-bars {
  display: flex;
  align-items: flex-end;
  gap: 7px;
  height: 48px;
  margin-top: 1rem;
}
.dp-mini-bar {
  flex: 1;
  background: rgba(255, 255, 255, 0.24);
  border-radius: 5px 5px 2px 2px;
  transition: height 500ms ease-out;
}
.dp-mini-bar.active {
  background: #8CC4F2;
}

/* White Summary Cards */
.dp-card {
  background: var(--hp-card);
  border: 1px solid var(--hp-border);
  border-radius: var(--hp-radius-card);
  padding: 1.2rem 1.3rem;
  box-shadow: var(--hp-shadow);
  animation: hpPageFade var(--hp-med) ease-out both;
  transition: box-shadow var(--hp-fast) ease-out, border-color var(--hp-fast) ease-out, transform var(--hp-fast) ease-out;
}
.dp-card:hover {
  box-shadow: var(--hp-shadow-hover);
  border-color: rgba(47, 127, 209, 0.42);
  transform: translateY(-2px);
}
.dp-card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 0.6rem;
}
.dp-card-title-row {
  display: flex;
  align-items: center;
  gap: 10px;
}

/* Unified Icon Boxes + Per-Disease Accents (icons ONLY) */
.dp-icon-box {
  width: 34px;
  height: 34px;
  border-radius: 10px;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  background: var(--hp-blue-soft);
  color: var(--hp-navy);
}
.dp-icon-box.blue { background: var(--hp-blue-soft); color: var(--hp-blue); }
.dp-icon-box.navy { background: var(--hp-navy); color: #FFFFFF; }
.dp-icon-box.heart { background: var(--hp-heart-soft); color: var(--hp-heart); }
.dp-icon-box.diabetes { background: var(--hp-diabetes-soft); color: var(--hp-diabetes); }
.dp-icon-box.bc { background: var(--hp-bc-soft); color: var(--hp-bc); }

.dp-card-title {
  font-size: 0.96rem;
  font-weight: 700;
  color: var(--hp-navy);
  line-height: 1.2;
}
.dp-card-sub {
  font-size: 0.77rem;
  color: var(--hp-muted);
  font-weight: 500;
}
.dp-stat-big {
  font-size: 2.05rem;
  font-weight: 800;
  color: var(--hp-navy);
  letter-spacing: -0.03em;
  line-height: 1.08;
}
.dp-stat-big.blue { color: var(--hp-blue-text); }

/* Status Badges — Teal #13A38B used strictly for Completed ("Done") states */
.dp-badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 700;
  white-space: nowrap;
  animation: hpBadgePop var(--hp-med) ease-out both;
  transition: background-color var(--hp-med) ease-out, color var(--hp-med) ease-out, border-color var(--hp-med) ease-out;
}
.dp-badge.done {
  background: var(--hp-teal-soft);
  color: var(--hp-teal-text);
}
.dp-badge.done::before {
  background: var(--hp-teal) !important;
}
.dp-badge.in_progress, .dp-badge.blue {
  background: var(--hp-blue-soft);
  color: var(--hp-blue-text);
}
.dp-badge.not_started, .dp-badge.pending {
  background: #F1F5FA;
  color: var(--hp-muted);
  border: 1px solid var(--hp-border);
}
/* Non-judgmental result badges (Navy vs Blue — NO red/green) */
.dp-badge.est_high, .dp-badge.pos {
  background: var(--hp-navy);
  color: #FFFFFF;
}
.dp-badge.est_low, .dp-badge.neg {
  background: var(--hp-blue-soft);
  color: var(--hp-blue-text);
  border: 1px solid rgba(47, 127, 209, 0.25);
}
.dp-badge.dot::before {
  content: "";
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
  display: inline-block;
}

/* Section Heading */
.dp-sec-head {
  display: flex;
  align-items: center;
  gap: 10px;
  margin: 0.95rem 0 0.55rem 0;
  animation: hpPageFade var(--hp-med) ease-out both;
}
.dp-sec-title {
  font-size: 1.08rem;
  font-weight: 800;
  color: var(--hp-navy);
  letter-spacing: -0.02em;
  margin: 0;
}
.dp-sec-sub {
  font-size: 0.79rem;
  color: var(--hp-muted);
  margin: 0;
  font-weight: 500;
}

/* Clearly Visible Research Demo Disclaimer */
.dp-disclaimer {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  background: var(--hp-card);
  border: 1px solid var(--hp-border);
  border-left: 4px solid var(--hp-blue);
  border-radius: 12px;
  padding: 0.68rem 0.95rem;
  font-size: 0.80rem;
  color: var(--hp-text);
  line-height: 1.44;
  margin: 0.25rem 0 0.95rem 0;
}
.dp-disclaimer strong { color: var(--hp-navy); }

/* Compact Status Row */
.dp-status-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 8px 10px;
  background: var(--hp-bg);
  border: 1px solid var(--hp-border);
  border-radius: 12px;
  margin-bottom: 7px;
  transition: background-color var(--hp-fast) ease-out, border-color var(--hp-fast) ease-out;
}
.dp-status-row:hover {
  background: var(--hp-blue-soft);
  border-color: rgba(47, 127, 209, 0.38);
}
.dp-status-left {
  display: flex;
  align-items: center;
  gap: 8px;
}
.dp-status-name {
  font-size: 0.82rem;
  font-weight: 700;
  color: var(--hp-text);
  line-height: 1.15;
}
.dp-status-meta {
  font-size: 0.71rem;
  color: var(--hp-muted);
}

/* Progress track & smooth bar fill */
.dp-prog-track {
  height: 7px;
  background: #E8EFF7;
  border-radius: 999px;
  overflow: hidden;
}
.dp-prog-fill {
  height: 100%;
  border-radius: 999px;
  transition: width 550ms ease-out, background-color var(--hp-med) ease-out;
}

/* Faded Sample Chart Preview (Empty Results State) */
.hp-sample-preview {
  background: var(--hp-bg);
  border: 1px dashed #B9CBE0;
  border-radius: 16px;
  padding: 1.1rem 1.2rem;
  margin-top: 0.5rem;
}
.hp-sample-pill {
  display: inline-block;
  background: var(--hp-card);
  border: 1px solid var(--hp-border);
  color: var(--hp-muted);
  font-size: 0.72rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  padding: 4px 10px;
  border-radius: 999px;
  margin-bottom: 0.85rem;
}
.hp-sample-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 14px;
}
.hp-sample-card {
  background: rgba(255, 255, 255, 0.76);
  border: 1px solid var(--hp-border);
  border-radius: 14px;
  padding: 0.85rem 1rem;
}
.hp-sample-card-title {
  font-size: 0.78rem;
  font-weight: 700;
  color: var(--hp-muted);
  margin-bottom: 0.5rem;
}

/* Responsive mobile layout */
@media (max-width: 900px) {
  .block-container {
    padding-left: 1rem !important;
    padding-right: 0.9rem !important;
  }
  .dp-hero-title {
    font-size: 1.5rem;
  }
  .dp-welcome-panel {
    padding: 1.1rem 1.15rem;
  }
  .dp-welcome-emblem {
    width: 58px;
    height: 58px;
    border-radius: 16px;
  }
  .dp-patient-chip {
    display: none;
  }
  section[data-testid="stSidebar"]::after {
    width: 14px;
    height: 54px;
    line-height: 54px;
    font-size: 14px;
  }
}

/* Accessibility: respect reduced-motion preferences */
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
    scroll-behavior: auto !important;
  }
  .hp-ecg-draw {
    stroke-dashoffset: 0 !important;
  }
}
</style>
"""


def render_html(html: str) -> None:
    """Safely render raw HTML without Markdown indented-code-block escaping."""
    compact = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def inject_theme(drawer_open: bool = False) -> None:
    """Inject the unified CSS design system."""
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
    if drawer_open:
        st.markdown(
            """
            <style>
            section[data-testid="stSidebar"] {
              transform: translateX(0) !important;
              box-shadow: 16px 0 42px rgba(20, 58, 107, 0.16) !important;
            }
            section[data-testid="stSidebar"]::after {
              opacity: 0 !important;
              pointer-events: none !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Shared Layout Helpers
# ---------------------------------------------------------------------------

def render_top_bar(patient_info: Mapping[str, object]) -> None:
    """Render top brand + floating pill navigation (no hamburger button)."""
    active_page = st.session_state["active_page"]
    patient_ref = str(patient_info.get("patient_ref") or "").strip() or "Guest Session"
    age = patient_info.get("age")
    sex = patient_info.get("sex")
    sub_parts = []
    if age is not None:
        sub_parts.append(f"{age} yrs")
    if sex in ("Female", "Male"):
        sub_parts.append(str(sex))
    patient_sub = " · ".join(sub_parts) if sub_parts else "No profile yet"

    col_brand, col_nav, col_chip = st.columns(
        [1.28, 2.95, 1.05], vertical_alignment="center"
    )

    with col_brand:
        render_html(
            f"""
            <div class="dp-brand">
              <div class="dp-brand-logo-box">{caduceus_svg(size=30, color="#143A6B")}</div>
              <div>
                <div class="dp-brand-name">HealthPulse ML</div>
                <div class="dp-brand-sub">Health Assessment</div>
              </div>
            </div>
            """
        )

    with col_nav:
        with st.container(key="top_nav_pill_shell"):
            nav_cols = st.columns(4)
            for col, page_name in zip(nav_cols, NAV_PAGES):
                with col:
                    is_active = page_name == active_page
                    if st.button(
                        NAV_SHORT_LABELS[page_name],
                        key=f"topnav_{page_name}",
                        icon=NAV_MATERIAL_ICONS[page_name],
                        type="primary" if is_active else "secondary",
                        width="stretch",
                    ):
                        if not is_active:
                            navigate_to(page_name)
                            st.rerun()

    with col_chip:
        render_html(
            f"""
            <div class="dp-patient-chip">
              <div class="dp-avatar">{icon_svg("user", 16, "#143A6B")}</div>
              <div>
                <div class="dp-chip-title">{escape(patient_ref[:18])}</div>
                <div class="dp-chip-sub">{escape(patient_sub)}</div>
              </div>
            </div>
            """
        )


def render_section_header(icon: str, title: str, subtitle: str = "", tone: str = "blue") -> None:
    """Compact icon + heading + muted subtitle."""
    cls = "dp-icon-box blue" if tone == "blue" else "dp-icon-box"
    sub_html = f'<p class="dp-sec-sub">{escape(subtitle)}</p>' if subtitle else ""
    render_html(
        f"""
        <div class="dp-sec-head">
          <div class="{cls}">{icon_svg(icon, 17)}</div>
          <div>
            <p class="dp-sec-title">{escape(title)}</p>
            {sub_html}
          </div>
        </div>
        """
    )


def render_compact_disclaimer(short: bool = False) -> None:
    """Clearly visible Research Demo Only disclaimer."""
    if short:
        text = (
            "<strong>Research Demo Only:</strong> Uncalibrated statistical estimates from "
            "public datasets &mdash; <strong>not</strong> a medical diagnosis or treatment advice."
        )
    else:
        text = (
            "<strong>Research Demo Only:</strong> Displayed percentages are "
            "<strong>uncalibrated statistical estimates</strong> from separate public datasets "
            "&mdash; not clinically validated risk percentages, not a medical diagnosis, and not "
            "medication or treatment guidance."
        )
    render_html(
        f"""
        <div class="dp-disclaimer">
          {icon_svg("shield", 17, "#143A6B")}
          <div>{text}</div>
        </div>
        """
    )


def render_kpi_pills_html(items: List[Dict[str, str]]) -> str:
    """Build compact accessible KPI pills."""
    pills = []
    for item in items:
        tone = item.get("tone", "navy")
        circle_cls = (
            "dp-kpi-circle teal"
            if tone == "teal"
            else ("dp-kpi-circle blue" if tone == "blue" else "dp-kpi-circle")
        )
        pills.append(
            f'<div class="dp-kpi-pill">'
            f'<div class="{circle_cls}">{icon_svg(item["icon"], 16)}</div>'
            f'<div><div class="dp-kpi-val">{escape(item["value"])}</div>'
            f'<div class="dp-kpi-lbl">{escape(item["label"])}</div></div>'
            f'</div>'
        )
    return f'<div class="dp-kpi-pills">{"".join(pills)}</div>'


def render_hero_header(
    title: str,
    subtitle: str,
    kpi_pills: Optional[List[Dict[str, str]]] = None,
) -> None:
    """Top page hero row with Navy title and optional KPI pills."""
    pills_html = render_kpi_pills_html(kpi_pills) if kpi_pills else ""
    render_html(
        f"""
        <div class="dp-hero-row">
          <div>
            <h1 class="dp-hero-title">{escape(title)}</h1>
            <p class="dp-hero-sub">{escape(subtitle)}</p>
          </div>
          {pills_html}
        </div>
        """
    )


def render_featured_teal_card(
    kicker: str,
    kicker_icon: str,
    big_value: str,
    subtitle: str,
    bars: Optional[List[int]] = None,
    min_height: int = 215,
) -> None:
    """Render the Navy spotlight card (keeps helper name for compatibility)."""
    bar_heights = bars or [34, 48, 38, 62, 54, 78, 66, 92, 74, 86]
    bar_html = "".join(
        f'<div class="dp-mini-bar{" active" if i == len(bar_heights) - 1 or h >= 85 else ""}" '
        f'style="height:{max(16, min(100, h))}%;"></div>'
        for i, h in enumerate(bar_heights)
    )
    render_html(
        f"""
        <div class="dp-spotlight-card" style="min-height:{min_height}px;">
          <div>
            <div class="dp-spotlight-kicker">{icon_svg(kicker_icon, 15, "#8CC4F2")} {escape(kicker)}</div>
            <div class="dp-spotlight-big">{escape(big_value)}</div>
            <div class="dp-spotlight-sub">{escape(subtitle)}</div>
          </div>
          <div class="dp-mini-bars">{bar_html}</div>
        </div>
        """
    )


def render_badge_html(text: str, variant: str = "not_started", dot: bool = False) -> str:
    """Return a clean rounded pill badge."""
    dot_cls = " dot" if dot else ""
    return f'<span class="dp-badge {variant}{dot_cls}">{escape(text)}</span>'
