"""Shared look and feel for the CAMUF dashboard.

Every page calls these helpers so headers, cards, empty states and
method colours are consistent across the app.
"""

from __future__ import annotations

import base64
from functools import lru_cache
from html import escape
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
import streamlit as st


ASSET_DIR = Path(__file__).resolve().parents[1] / "assets"


# ============================================================
# COLOUR TOKENS
# ============================================================

# Fixed categorical order, validated for colour-vision deficiency
# (adjacent CVD delta-E >= 9). A method keeps its colour everywhere.
METHOD_ORDER = ["MC Dropout", "Enhanced TTA", "Deep Ensemble", "CAMUF"]

METHOD_COLORS = {
    "MC Dropout": "#2a78d6",
    "Enhanced TTA": "#eb6834",
    "Deep Ensemble": "#1baf7a",
    "CAMUF": "#6250d6",
}

# Names used in the result files -> display names.
METHOD_ALIASES = {
    "MC Dropout": "MC Dropout",
    "MC raw": "MC Dropout",
    "mc": "MC Dropout",
    "mc_dropout": "MC Dropout",
    "TTA": "Enhanced TTA",
    "TTA raw": "Enhanced TTA",
    "tta": "Enhanced TTA",
    "Enhanced TTA": "Enhanced TTA",
    "Deep Ensemble": "Deep Ensemble",
    "DE raw": "Deep Ensemble",
    "ensemble": "Deep Ensemble",
    "deep_ensemble": "Deep Ensemble",
    "CAMUF": "CAMUF",
    "CAMUF-MLP": "CAMUF",
}

TEXT_PRIMARY = "#12282a"
TEXT_SECONDARY = "#46595b"
TEXT_MUTED = "#6b7c7d"
SURFACE = "#ffffff"
BORDER = "#dbe6e5"
STATUS_GOOD = "#15803d"

# Interface accent colours (not used for data series).
BRAND = "#0e7c7b"
BRAND_DARK = "#0b3b3c"
BRAND_DEEP = "#062223"
BRAND_SOFT = "#e4f3f1"
BRAND_LINE = "#c3e3df"
BRAND_GLOW = "#2bb3aa"


def method_name(raw: str) -> str:
    return METHOD_ALIASES.get(raw, raw)


# ============================================================
# ICONS (inline SVG, stroke style)
# ============================================================

_ICON_PATHS = {
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m20 20-4-4"/>',
    "grid": '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/>'
    '<rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    "globe": '<circle cx="12" cy="12" r="9"/><path d="M3 12h18"/><path d="M12 3a14 14 0 0 1 0 18a14 14 0 0 1 0-18"/>',
    "layers": '<path d="m12 3 9 5-9 5-9-5 9-5z"/><path d="m3 13 9 5 9-5"/>',
    "scan": '<path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3"/>'
    '<circle cx="12" cy="12" r="3.5"/>',
    "unet": '<path d="M4 5v6a4 4 0 0 0 4 4h8a4 4 0 0 0 4-4V5"/><path d="M8 5v5M16 5v5M12 15v4"/>',
    "sliders": '<path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12"/><circle cx="16" cy="6" r="2"/>'
    '<circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/>',
    "fusion": '<circle cx="5" cy="6" r="2"/><circle cx="5" cy="18" r="2"/><circle cx="12" cy="12" r="2.5"/>'
    '<circle cx="19" cy="12" r="2"/><path d="M6.6 7.4 10 10.4M6.6 16.6l3.4-3M14.5 12H17"/>',
    "flag": '<path d="M12 3 2 20h20L12 3z"/><path d="M12 10v4M12 17h.01"/>',
    "users": '<circle cx="9" cy="8" r="3.5"/><path d="M2.5 20a6.5 6.5 0 0 1 13 0"/>'
    '<path d="M16 4.5a3.5 3.5 0 0 1 0 7M18 14a6 6 0 0 1 3.5 6"/>',
    "chart": '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
}


def icon(name: str, size: int = 20) -> str:
    """Inline SVG icon that inherits the text colour."""
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f"{_ICON_PATHS[name]}</svg>"
    )


@lru_cache(maxsize=None)
def image_uri(name: str) -> str:
    """Base64 data URI for an image in assets/ (used inside HTML blocks)."""
    path = ASSET_DIR / name
    mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else f"image/{path.suffix.lstrip('.')}"
    if path.suffix.lower() == ".svg":
        mime = "image/svg+xml"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


# ============================================================
# GLOBAL STYLE
# ============================================================

_CSS = f"""
<style>
@import url("https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap");

:root {{
    --camuf-text: {TEXT_PRIMARY};
    --camuf-text-2: {TEXT_SECONDARY};
    --camuf-muted: {TEXT_MUTED};
    --camuf-surface: {SURFACE};
    --camuf-border: {BORDER};
    --camuf-brand: {BRAND};
    --camuf-brand-dark: {BRAND_DARK};
    --camuf-brand-deep: {BRAND_DEEP};
    --camuf-brand-soft: {BRAND_SOFT};
    --camuf-brand-line: {BRAND_LINE};
    --camuf-glow: {BRAND_GLOW};
    --camuf-serif: "Newsreader", Georgia, "Times New Roman", serif;
    --camuf-shadow: 0 1px 2px rgba(8, 52, 54, 0.06), 0 10px 28px -16px rgba(8, 52, 54, 0.22);
    --camuf-dark-bg: radial-gradient(1200px 380px at 88% -10%, rgba(45, 212, 191, 0.30), transparent 60%),
        radial-gradient(700px 300px at -5% 110%, rgba(14, 165, 233, 0.20), transparent 60%),
        linear-gradient(135deg, #062223 0%, #0b3b3c 55%, #0f6466 100%);
}}

/* Layout */
.block-container {{
    padding-top: 3.2rem;
    padding-bottom: 3rem;
    max-width: 1320px;
}}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
[data-testid="stHeading"] h2 {{
    font-family: var(--camuf-serif); font-weight: 600;
    font-size: 1.6rem !important; color: var(--camuf-brand-dark);
}}
[data-testid="stHeading"] h3 {{
    font-size: 1.12rem !important; color: var(--camuf-text);
    border-left: 3px solid var(--camuf-brand); padding: 0.1rem 0 0.1rem 0.65rem !important;
    margin-top: 0.6rem;
}}

/* Hide Streamlit developer chrome */
[data-testid="stAppDeployButton"],
footer {{ display: none !important; }}

/* Sidebar: dark navy */
[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #062223 0%, #0b3637 60%, #0e4546 100%);
    border-right: none;
}}
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] span,
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] [data-testid="stIconMaterial"] {{
    color: #c2dedb !important;
}}
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover {{
    background: rgba(255, 255, 255, 0.07) !important;
}}
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {{
    background: rgba(45, 212, 191, 0.18) !important;
    box-shadow: inset 3px 0 0 #5eead4;
}}
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] span,
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] [data-testid="stIconMaterial"] {{
    color: #ffffff !important; font-weight: 600;
}}
[data-testid="stSidebar"] [data-testid="stNavSectionHeader"],
[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] * {{
    color: #7fa9a5 !important; text-transform: uppercase; letter-spacing: 0.08em; font-size: 0.72rem !important;
}}
[data-testid="stSidebar"] [data-testid="stSidebarHeader"] button,
[data-testid="stSidebar"] [data-testid="stSidebarHeader"] [data-testid="stIconMaterial"] {{
    color: #c2dedb !important;
}}
[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"] {{ border-color: rgba(255, 255, 255, 0.12); }}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{ color: #93b5b1 !important; }}
[data-testid="stSidebar"] [data-testid="stExpander"] details {{
    background: rgba(255, 255, 255, 0.05); border-color: rgba(255, 255, 255, 0.14);
}}
[data-testid="stSidebar"] [data-testid="stExpander"] summary,
[data-testid="stSidebar"] [data-testid="stExpander"] summary * {{ color: #d9eeeb !important; }}
.camuf-status {{ font-size: 0.8rem; color: #c2dedb; margin: 0.15rem 0; }}
.camuf-status .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 0.45rem; }}
.camuf-side-card {{
    background: rgba(255, 255, 255, 0.06); border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 12px; padding: 0.8rem 0.9rem; margin: 0.4rem 0 0.8rem 0;
}}
.camuf-side-kicker {{ font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.08em; color: #5eead4; font-weight: 700; }}
.camuf-side-title {{ color: #ffffff; font-weight: 600; font-size: 0.9rem; margin: 0.2rem 0 0.15rem 0; line-height: 1.35; }}
.camuf-side-text {{ color: #a6c5c1; font-size: 0.78rem; line-height: 1.45; }}

/* Hero (home page) */
.camuf-hero {{
    position: relative; overflow: hidden;
    background: var(--camuf-dark-bg);
    border-radius: 20px; padding: 2.1rem 2.2rem 1.8rem 2.2rem; margin-bottom: 1.4rem;
    display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr); gap: 2rem; align-items: center;
    box-shadow: 0 18px 40px -22px rgba(4, 32, 33, 0.65);
}}
.camuf-hero::before {{
    content: ""; position: absolute; inset: 0; pointer-events: none;
    background-image: radial-gradient(rgba(255, 255, 255, 0.10) 1px, transparent 1px);
    background-size: 22px 22px;
    mask-image: linear-gradient(90deg, rgba(0, 0, 0, 0.9), transparent 65%);
    -webkit-mask-image: linear-gradient(90deg, rgba(0, 0, 0, 0.9), transparent 65%);
}}
.camuf-hero > * {{ position: relative; }}
.camuf-pill {{
    display: inline-flex; align-items: center; gap: 0.5rem;
    background: rgba(255, 255, 255, 0.10); border: 1px solid rgba(255, 255, 255, 0.18);
    color: #d3f2ed; font-size: 0.74rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
    padding: 0.3rem 0.75rem; border-radius: 999px;
}}
.camuf-pill .dot {{ width: 7px; height: 7px; border-radius: 50%; background: #4ade80; box-shadow: 0 0 0 3px rgba(74, 222, 128, 0.25); }}
.camuf-hero-title {{
    font-family: var(--camuf-serif); color: #ffffff; font-weight: 600;
    font-size: 3.6rem; line-height: 1; margin: 0.9rem 0 0.35rem 0; letter-spacing: -0.01em;
}}
.camuf-hero-sub {{ font-family: var(--camuf-serif); color: #b4e4dd; font-size: 1.35rem; line-height: 1.3; margin-bottom: 0.85rem; }}
.camuf-hero-lead {{ color: rgba(232, 246, 244, 0.82); font-size: 0.98rem; line-height: 1.65; max-width: 640px; margin: 0; }}
.camuf-hero-stats {{
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.6rem; margin-top: 1.4rem;
}}
.camuf-hero-stat {{
    background: rgba(255, 255, 255, 0.07); border: 1px solid rgba(255, 255, 255, 0.13);
    border-radius: 12px; padding: 0.65rem 0.8rem;
}}
.camuf-hero-stat b {{ display: block; color: #ffffff; font-family: var(--camuf-serif); font-size: 1.55rem; font-weight: 600; line-height: 1.1; }}
.camuf-hero-stat span {{ color: #9fcac4; font-size: 0.76rem; }}
.camuf-hero-figure {{
    margin: 0; background: rgba(2, 16, 17, 0.55); border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 16px; padding: 0.7rem; box-shadow: 0 20px 40px -20px rgba(0, 0, 0, 0.6);
}}
.camuf-hero-figure img {{ width: 100%; display: block; border-radius: 10px; aspect-ratio: 1 / 1; object-fit: cover; }}
.camuf-hero-figure figcaption {{ display: flex; justify-content: space-between; align-items: center; gap: 0.8rem; padding: 0.65rem 0.25rem 0.15rem 0.25rem; }}
.camuf-hero-figure .cap-title {{ color: #ffffff; font-size: 0.85rem; font-weight: 600; }}
.camuf-hero-figure .cap-sub {{ color: #8fb7b2; font-size: 0.74rem; }}
.camuf-scale {{ display: flex; align-items: center; gap: 0.4rem; color: #8fb7b2; font-size: 0.7rem; white-space: nowrap; }}
.camuf-scale i {{ display: inline-block; width: 64px; height: 7px; border-radius: 999px; background: linear-gradient(90deg, #200000, #b30000, #ff5a00, #ffd200, #ffffff); }}

/* Page header (other pages): compact dark band */
.camuf-header {{
    position: relative; overflow: hidden;
    background: var(--camuf-dark-bg);
    border-radius: 18px; padding: 1.6rem 1.9rem 1.45rem 1.9rem; margin-bottom: 1.4rem;
    box-shadow: 0 16px 36px -24px rgba(4, 32, 33, 0.7);
}}
.camuf-header::before {{
    content: ""; position: absolute; inset: 0; pointer-events: none;
    background-image: radial-gradient(rgba(255, 255, 255, 0.09) 1px, transparent 1px);
    background-size: 22px 22px;
    mask-image: linear-gradient(90deg, transparent 45%, rgba(0, 0, 0, 0.9));
    -webkit-mask-image: linear-gradient(90deg, transparent 45%, rgba(0, 0, 0, 0.9));
}}
.camuf-header > * {{ position: relative; }}
.camuf-eyebrow {{
    text-transform: uppercase; letter-spacing: 0.09em;
    font-size: 0.74rem; font-weight: 700; color: #5eead4;
    margin-bottom: 0.45rem;
}}
.camuf-title {{
    font-family: var(--camuf-serif) !important;
    font-size: 2.3rem; font-weight: 600; color: #ffffff;
    line-height: 1.12; margin: 0 0 0.55rem 0; padding: 0;
}}
.camuf-lead {{ font-size: 1rem; color: rgba(232, 246, 244, 0.8); max-width: 920px; line-height: 1.6; margin: 0; }}
.camuf-tags {{ margin-top: 0.95rem; display: flex; flex-wrap: wrap; gap: 0.4rem; }}
.camuf-tag {{
    font-size: 0.76rem; font-weight: 500; color: #d3f2ed;
    background: rgba(255, 255, 255, 0.09); border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 999px; padding: 0.2rem 0.72rem;
}}

/* Section headers */
.camuf-section {{ display: flex; align-items: flex-start; gap: 0.85rem; margin: 2.2rem 0 1rem 0; }}
.camuf-section-no {{
    flex: none; width: 38px; height: 38px; border-radius: 11px;
    background: linear-gradient(135deg, var(--camuf-brand) 0%, #14a39e 100%); color: #ffffff;
    font-weight: 700; font-size: 0.86rem; display: flex; align-items: center; justify-content: center;
    box-shadow: 0 6px 14px -6px rgba(14, 124, 123, 0.6);
}}
.camuf-section-title {{ font-family: var(--camuf-serif); font-size: 1.65rem; font-weight: 600; color: var(--camuf-brand-dark); line-height: 1.15; }}
.camuf-section-sub {{ font-size: 0.9rem; color: var(--camuf-muted); margin-top: 0.15rem; }}

/* KPI cards */
.camuf-kpis {{
    display: grid; gap: 0.9rem; margin: 0.2rem 0 1.3rem 0;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
}}
.camuf-kpi {{
    position: relative; overflow: hidden;
    background: var(--camuf-surface); border: 1px solid var(--camuf-border);
    border-radius: 14px; padding: 1rem 1.15rem 1.05rem 1.15rem;
    box-shadow: var(--camuf-shadow);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}}
.camuf-kpi:hover {{ transform: translateY(-2px); box-shadow: 0 2px 4px rgba(8, 52, 54, 0.06), 0 16px 32px -16px rgba(8, 52, 54, 0.3); }}
.camuf-kpi::after {{
    content: ""; position: absolute; left: 0; right: 0; top: 0; height: 3px;
    background: linear-gradient(90deg, var(--camuf-brand), #2bb3aa);
}}
.camuf-kpi-head {{ display: flex; align-items: center; gap: 0.6rem; }}
.camuf-kpi-icon {{
    flex: none; width: 34px; height: 34px; border-radius: 10px;
    background: var(--camuf-brand-soft); color: var(--camuf-brand);
    display: flex; align-items: center; justify-content: center;
}}
.camuf-kpi-label {{
    font-size: 0.74rem; color: var(--camuf-muted); font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.05em; line-height: 1.3;
}}
.camuf-kpi-row {{ display: flex; align-items: baseline; gap: 0.55rem; flex-wrap: wrap; margin-top: 0.45rem; }}
.camuf-kpi-value {{
    font-family: var(--camuf-serif);
    font-size: 2.2rem; font-weight: 600; color: var(--camuf-brand-dark);
    line-height: 1.1; font-variant-numeric: tabular-nums;
}}
.camuf-delta {{
    display: inline-flex; align-items: center; gap: 0.2rem;
    font-size: 0.74rem; font-weight: 600; border-radius: 999px; padding: 0.12rem 0.5rem;
    background: #e8f6ee; color: {STATUS_GOOD};
}}
.camuf-delta.neutral {{ background: var(--camuf-brand-soft); color: var(--camuf-brand-dark); }}
.camuf-kpi-note {{ font-size: 0.8rem; color: var(--camuf-text-2); margin-top: 0.3rem; }}
.camuf-progress {{
    height: 7px; border-radius: 999px; background: var(--camuf-brand-soft);
    margin: 0.6rem 0 0.35rem 0; overflow: hidden;
}}
.camuf-progress span {{ display: block; height: 100%; border-radius: 999px; }}
.camuf-mini {{ display: flex; align-items: center; gap: 0.45rem; margin-top: 0.35rem; font-size: 0.74rem; }}
.camuf-mini-label {{ width: 5.8rem; color: var(--camuf-text-2); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.camuf-mini-track {{ flex: 1; height: 7px; border-radius: 999px; background: #eaf2f1; overflow: hidden; }}
.camuf-mini-track span {{ display: block; height: 100%; border-radius: 999px; }}
.camuf-mini-value {{ width: 2.6rem; text-align: right; color: var(--camuf-text); font-variant-numeric: tabular-nums; }}

/* White panels: bordered containers that start with a panel_heading() */
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .camuf-panel-title) {{
    background: var(--camuf-surface);
    border-color: var(--camuf-border) !important;
    border-radius: 14px !important;
    box-shadow: var(--camuf-shadow);
}}
.camuf-panel-title {{ font-weight: 650; font-size: 1rem; color: var(--camuf-text); margin: 0 0 0.1rem 0; }}
.camuf-panel-sub {{ font-size: 0.82rem; color: var(--camuf-muted); margin: 0 0 0.3rem 0; }}

/* Generic cards */
.camuf-card {{
    position: relative;
    background: var(--camuf-surface); border: 1px solid var(--camuf-border);
    border-radius: 14px; padding: 1.1rem 1.2rem; height: 100%;
    box-shadow: var(--camuf-shadow);
}}
/* Equal-height cards when they sit side by side in st.columns */
[data-testid="stColumn"]:has(.camuf-card) > [data-testid="stVerticalBlock"],
[data-testid="stColumn"]:has(.camuf-card) [data-testid="stElementContainer"]:has(.camuf-card),
[data-testid="stColumn"]:has(.camuf-card) [data-testid="stMarkdown"]:has(.camuf-card),
[data-testid="stColumn"]:has(.camuf-card) [data-testid="stMarkdown"]:has(.camuf-card) > div,
[data-testid="stColumn"]:has(.camuf-card) [data-testid="stMarkdownContainer"]:has(.camuf-card) {{
    height: 100%;
}}
.camuf-card-title {{ margin: 0 0 0.35rem 0; font-size: 1rem; font-weight: 650; color: var(--camuf-text); line-height: 1.3; }}
.camuf-card p {{ margin: 0; font-size: 0.88rem; color: var(--camuf-text-2); line-height: 1.55; }}
.camuf-card-icon {{
    width: 40px; height: 40px; border-radius: 12px; margin-bottom: 0.7rem;
    display: flex; align-items: center; justify-content: center;
    background: var(--camuf-brand-soft); color: var(--camuf-brand);
}}
.camuf-card-link {{ display: inline-block; margin-top: 0.7rem; font-size: 0.8rem; font-weight: 600; color: var(--camuf-brand); }}
.camuf-step-no {{
    display: inline-flex; width: 26px; height: 26px; border-radius: 50%;
    background: var(--camuf-brand-soft); color: var(--camuf-brand);
    border: 1px solid var(--camuf-brand-line);
    font-size: 0.8rem; font-weight: 700;
    align-items: center; justify-content: center; margin-bottom: 0.55rem;
}}

/* Pipeline diagram */
.camuf-flow {{ display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 1.1rem; margin: 0.3rem 0 1rem 0; }}
.camuf-stage {{
    position: relative; background: var(--camuf-surface); border: 1px solid var(--camuf-border);
    border-radius: 14px; padding: 1rem 0.95rem 1rem 0.95rem; box-shadow: var(--camuf-shadow);
}}
.camuf-stage:not(:last-child)::after {{
    content: ""; position: absolute; right: -0.95rem; top: 2.05rem; width: 0.8rem; height: 2px;
    background: linear-gradient(90deg, var(--camuf-brand-line), var(--camuf-brand));
}}
.camuf-stage:not(:last-child)::before {{
    content: ""; position: absolute; right: -0.98rem; top: calc(2.05rem - 4px);
    border: 5px solid transparent; border-left: 6px solid var(--camuf-brand); border-right: none;
}}
.camuf-stage.highlight {{ background: linear-gradient(180deg, #f4f1ff 0%, #ffffff 100%); border-color: #d9d2fa; }}
.camuf-stage-top {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.7rem; }}
.camuf-stage-icon {{
    width: 40px; height: 40px; border-radius: 12px; display: flex; align-items: center; justify-content: center;
    background: var(--camuf-brand-soft); color: var(--camuf-brand);
}}
.camuf-stage.highlight .camuf-stage-icon {{ background: #ebe7fd; color: #6250d6; }}
.camuf-stage-no {{ font-size: 0.72rem; font-weight: 700; color: var(--camuf-muted); letter-spacing: 0.06em; }}
.camuf-stage-title {{ margin: 0 0 0.3rem 0; font-size: 0.95rem; font-weight: 650; color: var(--camuf-text); line-height: 1.3; }}
.camuf-stage p {{ margin: 0; font-size: 0.8rem; color: var(--camuf-text-2); line-height: 1.5; }}
.camuf-chips {{ display: flex; flex-wrap: wrap; gap: 0.25rem; margin-top: 0.55rem; }}
.camuf-chip {{
    font-size: 0.7rem; font-weight: 600; color: var(--camuf-brand-dark);
    background: var(--camuf-brand-soft); border-radius: 6px; padding: 0.1rem 0.4rem;
}}
.camuf-branch {{ display: flex; align-items: center; gap: 0.4rem; font-size: 0.78rem; color: var(--camuf-text); margin-top: 0.3rem; }}
.camuf-branch i {{ width: 9px; height: 9px; border-radius: 50%; flex: none; }}

/* Case gallery (dark imaging panel) */
.camuf-case {{
    background: radial-gradient(900px 300px at 100% 0%, rgba(45, 212, 191, 0.14), transparent 60%), #061819;
    border-radius: 18px; padding: 1.4rem 1.5rem 1.3rem 1.5rem; color: #d9eeeb;
    box-shadow: 0 18px 40px -24px rgba(4, 32, 33, 0.8);
}}
.camuf-case-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; flex-wrap: wrap; margin-bottom: 1rem; }}
.camuf-case-title {{ color: #ffffff; font-weight: 600; font-size: 1.02rem; }}
.camuf-case-sub {{ color: #8fb7b2; font-size: 0.82rem; margin-top: 0.15rem; }}
.camuf-case-badge {{
    font-size: 0.72rem; color: #b4e4dd; background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.14); border-radius: 999px; padding: 0.22rem 0.7rem; white-space: nowrap;
}}
.camuf-case-steps {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1.4rem; }}
.camuf-tile {{ position: relative; margin: 0; }}
.camuf-tile img {{
    width: 100%; aspect-ratio: 1 / 1; object-fit: cover; display: block;
    border-radius: 12px; border: 1px solid rgba(255, 255, 255, 0.12);
}}
.camuf-case-steps .camuf-tile:not(:last-child)::after {{
    content: "›"; position: absolute; right: -1.15rem; top: 38%; color: #5eead4; font-size: 1.6rem; font-weight: 700;
}}
.camuf-tile-step {{
    position: absolute; top: 0.5rem; left: 0.5rem; font-size: 0.68rem; font-weight: 700; color: #ffffff;
    background: rgba(4, 32, 33, 0.75); border: 1px solid rgba(255, 255, 255, 0.2);
    border-radius: 999px; padding: 0.08rem 0.5rem;
}}
.camuf-tile figcaption {{ margin-top: 0.5rem; }}
.camuf-tile-title {{ color: #ffffff; font-size: 0.85rem; font-weight: 600; display: flex; align-items: center; gap: 0.4rem; }}
.camuf-tile-title i {{ width: 9px; height: 9px; border-radius: 50%; flex: none; }}
.camuf-tile-sub {{ color: #8fb7b2; font-size: 0.75rem; line-height: 1.4; margin-top: 0.1rem; }}
.camuf-case-divider {{
    display: flex; align-items: center; gap: 0.8rem; margin: 1.4rem 0 0.9rem 0;
    color: #8fb7b2; font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700;
}}
.camuf-case-divider::after {{ content: ""; flex: 1; height: 1px; background: rgba(255, 255, 255, 0.12); }}
.camuf-case-maps {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 0.9rem; }}
.camuf-case-maps .camuf-tile img {{ border-top-width: 3px; }}
.camuf-case-maps .camuf-tile.best img {{ box-shadow: 0 0 0 2px #6250d6, 0 12px 28px -10px rgba(98, 80, 214, 0.8); }}
.camuf-case-foot {{ color: #8fb7b2; font-size: 0.78rem; margin-top: 1rem; line-height: 1.5; }}

/* Team */
.camuf-team {{ display: grid; grid-template-columns: 1fr; gap: 1.1rem; }}
.camuf-team-group {{ display: grid; grid-template-columns: repeat(var(--n), minmax(0, 1fr)); gap: 0.9rem; }}
.camuf-team-label {{
    grid-column: 1 / -1; font-size: 0.72rem; font-weight: 700; color: var(--camuf-muted);
    text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: -0.3rem;
}}
.camuf-person {{
    display: flex; align-items: center; gap: 0.75rem;
    background: var(--camuf-surface); border: 1px solid var(--camuf-border);
    border-radius: 14px; padding: 0.85rem 1rem; box-shadow: var(--camuf-shadow);
}}
.camuf-avatar {{
    flex: none; width: 44px; height: 44px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    color: #ffffff; font-weight: 700; font-size: 0.9rem;
    background: linear-gradient(135deg, var(--camuf-brand) 0%, #1f6f8b 100%);
}}
.camuf-person.staff .camuf-avatar {{ background: linear-gradient(135deg, #0b3b3c 0%, #46595b 100%); }}
.camuf-person-name {{ font-weight: 600; color: var(--camuf-text); font-size: 0.92rem; }}
.camuf-person-role {{ color: var(--camuf-muted); font-size: 0.78rem; }}

/* Empty state */
.camuf-empty {{
    background: #f4fbfa; border: 1px dashed #a9d6d1; border-radius: 14px;
    padding: 1.2rem 1.3rem; margin: 0.5rem 0 1.2rem 0;
}}
.camuf-empty h4 {{ margin: 0 0 0.35rem 0; color: var(--camuf-brand-dark); font-size: 1.02rem; }}
.camuf-empty p {{ margin: 0 0 0.7rem 0; color: var(--camuf-text-2); font-size: 0.9rem; }}
.camuf-empty ul {{ margin: 0; padding-left: 0; list-style: none; }}
.camuf-empty li {{ font-size: 0.85rem; color: var(--camuf-text-2); margin: 0.25rem 0; }}
.camuf-empty code {{ font-size: 0.8rem; }}
.camuf-ok {{ color: {STATUS_GOOD}; font-weight: 600; }}
.camuf-missing {{ color: var(--camuf-muted); font-weight: 600; }}

/* Notes (instead of coloured alert boxes) */
.camuf-note {{
    background: var(--camuf-surface); border: 1px solid var(--camuf-border);
    border-left: 3px solid var(--camuf-brand); border-radius: 10px;
    padding: 0.75rem 1rem; margin: 0.6rem 0 1rem 0;
    font-size: 0.9rem; line-height: 1.55; color: var(--camuf-text-2);
}}
.camuf-note strong {{ color: var(--camuf-text); }}
.camuf-note.finding {{ background: #eff8f7; }}
.camuf-note.caution {{ border-left-color: #b45309; background: #fffaf3; }}

/* Footer */
.camuf-footer {{
    margin-top: 2.8rem; padding: 1.1rem 1.3rem; border-radius: 14px;
    background: var(--camuf-dark-bg); color: #a6c5c1; font-size: 0.8rem;
    display: flex; justify-content: space-between; gap: 1rem; flex-wrap: wrap;
}}
.camuf-footer b {{ color: #ffffff; font-weight: 600; }}

/* Tabs: pill bar */
.stTabs [data-baseweb="tab-list"] {{
    gap: 0.25rem; background: var(--camuf-surface); border: 1px solid var(--camuf-border);
    border-radius: 12px; padding: 0.3rem; box-shadow: var(--camuf-shadow);
}}
.stTabs [data-baseweb="tab"] {{ padding: 0.45rem 0.95rem; border-radius: 9px; height: auto; }}
.stTabs [data-baseweb="tab"]:hover {{ background: #eef7f6; }}
.stTabs [aria-selected="true"] {{ background: var(--camuf-brand-soft); }}
.stTabs [aria-selected="true"] p {{ color: var(--camuf-brand-dark) !important; font-weight: 600; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}

/* Expanders and page links in the main area */
.stMainBlockContainer [data-testid="stExpander"] details {{ background: var(--camuf-surface); border-radius: 12px; }}
[data-testid="stPageLink"] a {{
    background: var(--camuf-brand-soft); border: 1px solid var(--camuf-brand-line); border-radius: 999px;
    padding: 0.25rem 0.9rem; width: fit-content;
}}
[data-testid="stPageLink"] a span {{ color: var(--camuf-brand-dark) !important; font-weight: 600; }}

/* Narrow screens */
@media (max-width: 1100px) {{
    .camuf-flow {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
    .camuf-stage::after, .camuf-stage::before {{ display: none; }}
    .camuf-case-maps {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
}}
@media (max-width: 900px) {{
    .camuf-team-group {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .camuf-hero {{ grid-template-columns: 1fr; padding: 1.5rem 1.3rem; }}
    .camuf-hero-figure {{ max-width: 420px; }}
    .camuf-hero-title {{ font-size: 2.8rem; }}
    .camuf-hero-stats {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .camuf-case-steps {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .camuf-case-steps .camuf-tile::after {{ display: none; }}
}}
@media (max-width: 640px) {{
    .camuf-flow {{ grid-template-columns: 1fr; }}
    .camuf-team-group {{ grid-template-columns: 1fr; }}
    .camuf-case-steps {{ grid-template-columns: 1fr 1fr; gap: 0.9rem; }}
    .camuf-case-maps {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .camuf-header {{ padding: 1.3rem 1.2rem; }}
    .camuf-title {{ font-size: 1.8rem; }}
    .camuf-section-title {{ font-size: 1.4rem; }}
}}
</style>
"""


def apply_style() -> None:
    """Inject the dashboard CSS. Call once per run (done in app.py)."""
    st.markdown(_CSS, unsafe_allow_html=True)


# ============================================================
# BUILDING BLOCKS
# ============================================================

def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def page_header(
    title: str,
    description: str = "",
    eyebrow: str = "",
    tags: Sequence[str] = (),
) -> None:
    """Consistent page title block (dark band)."""
    parts = ['<div class="camuf-header">']
    if eyebrow:
        parts.append(f'<div class="camuf-eyebrow">{escape(eyebrow)}</div>')
    parts.append(f'<div class="camuf-title">{escape(title)}</div>')
    if description:
        parts.append(f'<p class="camuf-lead">{escape(description)}</p>')
    if tags:
        chips = "".join(f'<span class="camuf-tag">{escape(t)}</span>' for t in tags)
        parts.append(f'<div class="camuf-tags">{chips}</div>')
    parts.append("</div>")
    _html("".join(parts))


def hero(
    kicker: str,
    title: str,
    subtitle: str,
    lead: str,
    stats: Sequence[tuple[str, str]],
    image: str,
    image_title: str,
    image_caption: str,
) -> None:
    """Home page banner: project text and key numbers on the left, an MRI example on the right."""
    stat_html = "".join(
        f'<div class="camuf-hero-stat"><b>{escape(value)}</b><span>{escape(label)}</span></div>'
        for value, label in stats
    )
    _html(
        '<div class="camuf-hero"><div>'
        f'<span class="camuf-pill"><span class="dot"></span>{escape(kicker)}</span>'
        f'<div class="camuf-hero-title">{escape(title)}</div>'
        f'<div class="camuf-hero-sub">{escape(subtitle)}</div>'
        f'<p class="camuf-hero-lead">{escape(lead)}</p>'
        f'<div class="camuf-hero-stats">{stat_html}</div>'
        "</div>"
        f'<figure class="camuf-hero-figure"><img src="{image_uri(image)}" alt="{escape(image_title)}"/>'
        f'<figcaption><div><div class="cap-title">{escape(image_title)}</div>'
        f'<div class="cap-sub">{escape(image_caption)}</div></div>'
        '<div class="camuf-scale">low <i></i> high</div></figcaption></figure>'
        "</div>"
    )


def section_header(number: int, title: str, subtitle: str = "") -> None:
    """Numbered section title used on the overview pages."""
    sub = f'<div class="camuf-section-sub">{escape(subtitle)}</div>' if subtitle else ""
    _html(
        f'<div class="camuf-section"><div class="camuf-section-no">{number:02d}</div>'
        f'<div><div class="camuf-section-title">{escape(title)}</div>{sub}</div></div>'
    )


def _mini_bars(bars: Sequence[tuple]) -> str:
    """Tiny labelled bars inside a KPI card: (label, value, colour, text)."""
    top = max(v for _, v, _, _ in bars) or 1
    rows = []
    for label, value, colour, text in bars:
        width = max(value / top * 100, 2)
        rows.append(
            f'<div class="camuf-mini"><span class="camuf-mini-label">{escape(label)}</span>'
            f'<span class="camuf-mini-track"><span style="width:{width:.1f}%;background:{colour}"></span></span>'
            f'<span class="camuf-mini-value">{escape(text)}</span></div>'
        )
    return "".join(rows)


def _progress(fraction: float, colour: str) -> str:
    width = min(max(fraction, 0), 1) * 100
    return (
        f'<div class="camuf-progress"><span style="width:{width:.1f}%;'
        f'background:linear-gradient(90deg,{BRAND},{colour})"></span></div>'
    )


def kpi_cards(items: Iterable) -> None:
    """Row of KPI cards.

    Each item is (label, value, note), (label, value, note, accent) or a dict
    with keys label, value, note and optionally
    icon: a name from _ICON_PATHS,
    delta: short text such as "+6.1% vs DE" (delta_good=False for a neutral chip),
    bars: [(label, value, colour, text), ...] for a mini comparison, or
    progress: (fraction, colour) for a thin progress bar.
    """
    cards = []
    for item in items:
        if isinstance(item, dict):
            label, value, note = item["label"], item["value"], item.get("note", "")
            bars, progress = item.get("bars"), item.get("progress")
            icon_name, delta, delta_good = item.get("icon"), item.get("delta"), item.get("delta_good", True)
        else:
            label, value, note = item[:3]
            bars, progress, icon_name, delta, delta_good = None, None, None, None, True
        head = f'<div class="camuf-kpi-label">{escape(label)}</div>'
        if icon_name:
            head = f'<div class="camuf-kpi-icon">{icon(icon_name, 18)}</div>{head}'
        delta_html = ""
        if delta:
            cls = "camuf-delta" if delta_good else "camuf-delta neutral"
            delta_html = f'<span class="{cls}">{escape(delta)}</span>'
        extra = ""
        if progress:
            extra += _progress(*progress)
        if bars:
            extra += _mini_bars(bars)
        note_html = f'<div class="camuf-kpi-note">{escape(note)}</div>' if note else ""
        cards.append(
            f'<div class="camuf-kpi"><div class="camuf-kpi-head">{head}</div>'
            f'<div class="camuf-kpi-row"><span class="camuf-kpi-value">{escape(value)}</span>{delta_html}</div>'
            f"{extra}{note_html}</div>"
        )
    _html(f'<div class="camuf-kpis">{"".join(cards)}</div>')


def info_card(title: str, body: str, step: int | None = None, icon_name: str | None = None, link: str = "") -> None:
    """Bordered card with a short title and text."""
    top = ""
    if icon_name:
        top = f'<div class="camuf-card-icon">{icon(icon_name, 20)}</div>'
    elif step is not None:
        top = f'<div class="camuf-step-no">{step}</div>'
    link_html = f'<div class="camuf-card-link">{escape(link)} →</div>' if link else ""
    _html(
        f'<div class="camuf-card">{top}<div class="camuf-card-title">{escape(title)}</div>'
        f"<p>{escape(body)}</p>{link_html}</div>"
    )


def pipeline(stages: Sequence[dict]) -> None:
    """Left-to-right workflow diagram.

    Each stage: title, body, icon, and optionally chips (list of str),
    branches (list of (label, colour)) and highlight (bool).
    """
    cells = []
    for number, stage in enumerate(stages, start=1):
        extra = ""
        if stage.get("chips"):
            chips = "".join(f'<span class="camuf-chip">{escape(c)}</span>' for c in stage["chips"])
            extra += f'<div class="camuf-chips">{chips}</div>'
        for label, colour in stage.get("branches", ()):
            extra += f'<div class="camuf-branch"><i style="background:{colour}"></i>{escape(label)}</div>'
        cls = "camuf-stage highlight" if stage.get("highlight") else "camuf-stage"
        cells.append(
            f'<div class="{cls}"><div class="camuf-stage-top">'
            f'<div class="camuf-stage-icon">{icon(stage["icon"], 20)}</div>'
            f'<span class="camuf-stage-no">STEP {number}</span></div>'
            f'<div class="camuf-stage-title">{escape(stage["title"])}</div><p>{escape(stage["body"])}</p>{extra}</div>'
        )
    _html(f'<div class="camuf-flow">{"".join(cells)}</div>')


def _tile(image: str, title: str, sub: str = "", step: str = "", colour: str = "", cls: str = "") -> str:
    step_html = f'<span class="camuf-tile-step">{escape(step)}</span>' if step else ""
    dot = f'<i style="background:{colour}"></i>' if colour else ""
    border = f' style="border-top-color:{colour}"' if colour else ""
    sub_html = f'<div class="camuf-tile-sub">{escape(sub)}</div>' if sub else ""
    return (
        f'<figure class="camuf-tile {cls}">{step_html}<img src="{image_uri(image)}" alt="{escape(title)}"{border}/>'
        f'<figcaption><div class="camuf-tile-title">{dot}{escape(title)}</div>{sub_html}</figcaption></figure>'
    )


def case_gallery(
    title: str,
    subtitle: str,
    badge: str,
    steps: Sequence[tuple[str, str, str]],
    maps_title: str,
    maps: Sequence[tuple[str, str, str, str]],
    footnote: str = "",
) -> None:
    """Dark imaging panel: a step-by-step walk through one slice, then a row of maps.

    steps: (image, title, subtitle); maps: (image, title, subtitle, colour).
    The last map is highlighted as the CAMUF result.
    """
    step_html = "".join(
        _tile(img, t, s, step=f"{i}") for i, (img, t, s) in enumerate(steps, start=1)
    )
    map_html = "".join(
        _tile(img, t, s, colour=c, cls="best" if i == len(maps) - 1 else "")
        for i, (img, t, s, c) in enumerate(maps)
    )
    foot = f'<div class="camuf-case-foot">{escape(footnote)}</div>' if footnote else ""
    _html(
        '<div class="camuf-case"><div class="camuf-case-head"><div>'
        f'<div class="camuf-case-title">{escape(title)}</div><div class="camuf-case-sub">{escape(subtitle)}</div>'
        f'</div><span class="camuf-case-badge">{escape(badge)}</span></div>'
        f'<div class="camuf-case-steps">{step_html}</div>'
        f'<div class="camuf-case-divider">{escape(maps_title)}</div>'
        f'<div class="camuf-case-maps">{map_html}</div>{foot}</div>'
    )


def team(groups: Sequence[tuple[str, Sequence[tuple[str, str]], bool]]) -> None:
    """Cards with initials, in labelled groups: (group label, [(name, role), ...], is_staff)."""
    # One column count for every group, so all cards share a width.
    columns = max(len(people) for _, people, _ in groups)
    blocks = []
    for label, people, staff in groups:
        cards = []
        for name, role in people:
            parts = [p for p in name.replace("Prof.", "").replace("Dr.", "").split() if p]
            initials = (parts[0][0] + parts[-1][0]).upper() if parts else "?"
            cls = "camuf-person staff" if staff else "camuf-person"
            cards.append(
                f'<div class="{cls}"><div class="camuf-avatar">{escape(initials)}</div>'
                f'<div><div class="camuf-person-name">{escape(name)}</div>'
                f'<div class="camuf-person-role">{escape(role)}</div></div></div>'
            )
        blocks.append(
            f'<div class="camuf-team-group" style="--n:{columns}">'
            f'<div class="camuf-team-label">{escape(label)}</div>{"".join(cards)}</div>'
        )
    _html(f'<div class="camuf-team">{"".join(blocks)}</div>')


def note(text: str, kind: str = "info", title: str = "") -> None:
    """Quiet callout used instead of Streamlit's coloured alert boxes.

    kind: "info" (blue rule), "finding" (blue rule, tinted) or "caution" (amber rule).
    """
    heading = f"<strong>{escape(title)}</strong> " if title else ""
    _html(f'<div class="camuf-note {escape(kind)}">{heading}{escape(text)}</div>')


def panel_heading(title: str, subtitle: str = "") -> None:
    """Title and one-line explanation at the top of a chart panel."""
    sub = f'<p class="camuf-panel-sub">{escape(subtitle)}</p>' if subtitle else ""
    _html(f'<p class="camuf-panel-title">{escape(title)}</p>{sub}')


def data_unavailable(
    title: str,
    description: str,
    requirements: Sequence[tuple[str, Path]],
    project_root: Path | None = None,
) -> None:
    """Explain which git-ignored artifacts a page needs and which are present."""
    rows = []
    for label, path in requirements:
        present = Path(path).exists()
        shown = path
        if project_root is not None:
            try:
                shown = Path(path).relative_to(project_root)
            except ValueError:
                pass
        status = (
            '<span class="camuf-ok">Available</span>'
            if present
            else '<span class="camuf-missing">Not found</span>'
        )
        rows.append(
            f"<li>{status} &nbsp;·&nbsp; {escape(label)} &nbsp;"
            f"<code>{escape(shown.as_posix() if isinstance(shown, Path) else str(shown))}</code></li>"
        )
    _html(
        '<div class="camuf-empty">'
        f"<h4>{escape(title)}</h4>"
        f"<p>{escape(description)}</p>"
        f'<ul>{"".join(rows)}</ul>'
        "</div>"
    )
    st.caption(
        "These files are produced by the notebooks and experiment scripts and are "
        "excluded from git because of their size. Copy them from the group cluster "
        "into the paths above, then reload the page. The Results Overview page works "
        "without them."
    )


def text_table(df: pd.DataFrame, formats: dict) -> pd.DataFrame:
    """Format numeric columns as text, showing missing values as a dash.

    st.dataframe ignores a Styler's na_rep and prints "None" instead.
    """
    out = df.copy()
    for column, pattern in formats.items():
        out[column] = out[column].map(lambda v: pattern.format(v) if pd.notna(v) else "–")
    return out


def footer() -> None:
    _html(
        '<div class="camuf-footer"><div><b>CAMUF Research Dashboard</b> · Praktikum project 2026 · '
        "Uncertainty-aware brain tumour segmentation</div>"
        "<div>Research prototype, not validated for clinical use.</div></div>"
    )


# ============================================================
# SIDEBAR
# ============================================================

def sidebar_project_card() -> None:
    """Short project summary shown under the navigation."""
    _html(
        '<div class="camuf-side-card"><div class="camuf-side-kicker">Praktikum project · 2026</div>'
        '<div class="camuf-side-title">Calibrated Adaptive Multi-source Uncertainty Fusion</div>'
        '<div class="camuf-side-text">Finds likely segmentation errors in brain tumour MRI by fusing '
        "three calibrated uncertainty estimates.</div></div>"
    )


def sidebar_data_status(sources: Sequence[tuple[str, Path]]) -> None:
    """Small availability list for the git-ignored data sources."""
    rows = []
    for label, path in sources:
        present = Path(path).exists()
        colour = "#4ade80" if present else "#64748b"
        state = "available" if present else "not found"
        rows.append(
            f'<div class="camuf-status"><span class="dot" style="background:{colour}"></span>'
            f"{escape(label)} — {state}</div>"
        )
    _html("".join(rows))
