"""
Streamlit Web Application for Depth-Detection Pipeline.

Clean, elegant interface for depth estimation and object detection.
"""

import os
import sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # Fix Intel OpenMP conflict on Windows
import streamlit as st
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
import io
import pandas as pd
from html import escape
from pathlib import Path
from tqdm import tqdm

# Add source directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Depth scale factors for converting depth to metric (meters)
# Different sources require d
# ifferent handling:
# - Depth-Anything: outputs inverse relative depth (higher = closer), needs inversion + scaling
# - Sensor depth: outputs direct depth in mm (higher = farther), needs division by 1000
DEPTH_SCALE_FACTOR_INDOOR = 1.0  # For Depth-Anything predictions (scaled to ~0-1.5m range for close objects)
DEPTH_SCALE_FACTOR_SENSOR_MM = 1000.0  # For sensor depth stored in millimeters

# Page configuration
st.set_page_config(
    page_title="Depth-Detection Pipeline",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Production UI styling
st.markdown("""
<style>
    :root {
        --bg-canvas: #f5efe4;
        --bg-surface: rgba(255, 255, 255, 0.82);
        --bg-surface-strong: rgba(255, 255, 255, 0.94);
        --bg-dark: #102834;
        --bg-dark-soft: #153a4b;
        --ink-strong: #101820;
        --ink-soft: #34424c;
        --line-soft: rgba(22, 37, 48, 0.12);
        --accent: #0f766e;
        --accent-warm: #c96f16;
        --radius-xl: 28px;
        --radius-lg: 22px;
        --radius-md: 18px;
        --radius-sm: 14px;
        --shadow-soft: 0 18px 40px rgba(16, 40, 52, 0.08);
        --shadow-strong: 0 24px 60px rgba(16, 40, 52, 0.18);
        --heading-font: "Georgia", "Cambria", "Times New Roman", serif;
        --body-font: "Aptos", "Segoe UI", "Helvetica Neue", sans-serif;
    }

    html, body, [class*="css"] {
        font-family: var(--body-font);
        color: var(--ink-strong);
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(circle at 10% 7%, rgba(15, 118, 110, 0.12), transparent 20%),
            radial-gradient(circle at 92% 4%, rgba(201, 111, 22, 0.14), transparent 18%),
            linear-gradient(180deg, #f5ede0 0%, #fbfaf6 28%, #f4f7f1 100%);
    }

    [data-testid="stHeader"] {
        background: rgba(245, 237, 224, 0.55);
        backdrop-filter: blur(10px);
    }

    .block-container {
        max-width: 1380px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4, h5, h6 {
        font-family: var(--heading-font);
        color: var(--ink-strong) !important;
        letter-spacing: -0.02em;
    }

    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3,
    [data-testid="stMarkdownContainer"] h4,
    [data-testid="stMarkdownContainer"] h5,
    [data-testid="stMarkdownContainer"] h6,
    [data-testid="stExpander"] h1,
    [data-testid="stExpander"] h2,
    [data-testid="stExpander"] h3,
    [data-testid="stExpander"] h4,
    [data-testid="stExpander"] h5,
    [data-testid="stExpander"] h6,
    .page-intro h2,
    .mode-brief h3,
    .empty-state h3,
    .page-stat strong {
        color: var(--ink-strong) !important;
    }

    [data-testid="stMarkdownContainer"] table,
    [data-testid="stMarkdownContainer"] table *,
    [data-testid="stMarkdownContainer"] th,
    [data-testid="stMarkdownContainer"] td {
        color: var(--ink-strong) !important;
    }

    [data-testid="stMarkdownContainer"] th {
        background: rgba(15, 118, 110, 0.08);
    }

    p, li, label, .stCaption, [data-testid="stCaptionContainer"] {
        color: var(--ink-soft);
    }

    .app-shell-hero {
        position: relative;
        overflow: hidden;
        padding: 2.6rem 2.5rem 2.25rem;
        margin-bottom: 1.4rem;
        border-radius: var(--radius-xl);
        background:
            radial-gradient(circle at top right, rgba(255, 255, 255, 0.16), transparent 26%),
            linear-gradient(135deg, var(--bg-dark) 0%, var(--bg-dark-soft) 52%, #0f766e 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: var(--shadow-strong);
        color: #f8f4eb;
    }

    .app-shell-hero::before,
    .app-shell-hero::after {
        content: "";
        position: absolute;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.08);
        filter: blur(2px);
    }

    .app-shell-hero::before {
        width: 220px;
        height: 220px;
        top: -80px;
        right: -30px;
    }

    .app-shell-hero::after {
        width: 140px;
        height: 140px;
        bottom: -40px;
        left: 45%;
    }

    .app-kicker {
        margin: 0 0 0.55rem;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: rgba(248, 244, 235, 0.74);
    }

    .app-shell-hero,
    .app-shell-hero h1,
    .app-shell-hero h2,
    .app-shell-hero h3,
    .app-shell-hero h4,
    .app-shell-hero h5,
    .app-shell-hero h6,
    .app-shell-hero p,
    .app-shell-hero span,
    .app-shell-hero strong {
        color: #fffaf2 !important;
    }

    .app-shell-hero .app-kicker {
        color: rgba(248, 244, 235, 0.78) !important;
    }

    .app-shell-hero h1 {
        margin: 0;
        font-size: clamp(2.4rem, 3.2vw, 3.9rem);
        color: #fffaf2;
    }

    .app-subtitle {
        max-width: 48rem;
        margin: 0.9rem 0 0;
        font-size: 1.02rem;
        line-height: 1.7;
        color: rgba(248, 244, 235, 0.85);
    }

    .hero-chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.75rem;
        margin-top: 1.5rem;
    }

    .hero-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.65rem;
        padding: 0.8rem 1rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.14);
        backdrop-filter: blur(10px);
    }

    .hero-chip span {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: rgba(248, 244, 235, 0.68);
    }

    .hero-chip strong {
        font-size: 0.96rem;
        font-weight: 600;
        color: #fffaf2;
    }

    .page-intro,
    .mode-brief,
    .empty-state {
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.92), rgba(245, 248, 244, 0.82));
        border: 1px solid var(--line-soft);
        box-shadow: var(--shadow-soft);
    }

    .page-intro {
        padding: 1.35rem 1.4rem;
        margin: 0.35rem 0 1.2rem;
        border-radius: var(--radius-lg);
    }

    .page-intro .eyebrow,
    .mode-brief-label,
    .empty-eyebrow {
        margin: 0;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: var(--accent);
    }

    .page-intro h2,
    .mode-brief h3,
    .empty-state h3 {
        margin: 0.3rem 0 0.45rem;
        color: var(--ink-strong) !important;
    }

    .page-intro p,
    .mode-brief p,
    .empty-state p {
        margin: 0;
        line-height: 1.65;
        color: #2c3942;
    }

    .page-intro-stats {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 0.8rem;
        margin-top: 1rem;
    }

    .page-stat {
        padding: 0.9rem 1rem;
        border-radius: var(--radius-md);
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.94), rgba(240, 245, 241, 0.88));
        border: 1px solid rgba(22, 37, 48, 0.08);
    }

    .page-stat span {
        display: block;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #74818a;
    }

    .page-stat strong {
        display: block;
        margin-top: 0.3rem;
        color: var(--ink-strong);
        font-size: 1rem;
        font-weight: 600;
    }

    .mode-brief {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        gap: 1rem;
        align-items: flex-start;
        padding: 1rem 1.15rem;
        margin: 0.85rem 0 1.25rem;
        border-radius: var(--radius-lg);
    }

    .mode-brief h3 {
        font-size: 1.3rem;
    }

    .mode-brief p {
        max-width: 42rem;
    }

    .empty-state {
        text-align: center;
        padding: 3rem 1.4rem;
        border-radius: 26px;
        border-style: dashed;
        border-color: rgba(15, 118, 110, 0.24);
        margin-top: 1rem;
    }

    .empty-state p {
        max-width: 34rem;
        margin: 0 auto;
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.96), rgba(246, 249, 245, 0.88));
        border: 1px solid var(--line-soft);
        padding: 1rem 1.05rem;
        border-radius: var(--radius-md);
        box-shadow: var(--shadow-soft);
    }

    div[data-testid="stMetricLabel"] {
        color: #42505a;
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.9rem;
        font-weight: 700;
        color: var(--ink-strong);
    }

    [data-testid="stMarkdownContainer"] hr {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(15, 118, 110, 0.28), transparent);
        margin: 1.6rem 0 1.25rem;
    }

    div[data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 0.55rem;
        padding: 0.35rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.54);
        border: 1px solid var(--line-soft);
    }

    div[data-testid="stTabs"] [data-baseweb="tab"] {
        padding: 0.7rem 1.05rem;
        border-radius: 999px;
        color: #263843;
        font-weight: 600;
    }

    div[data-testid="stTabs"] [aria-selected="true"] {
        background: linear-gradient(135deg, #d7f2ee 0%, #c1e8e2 100%);
        color: #123342 !important;
        box-shadow: 0 12px 28px rgba(18, 51, 66, 0.24);
    }

    div[data-testid="stTabs"] [aria-selected="true"] * {
        color: #123342 !important;
    }

    button[kind="primary"] {
        border: none !important;
        border-radius: 14px !important;
        color: #fff !important;
        background: linear-gradient(135deg, var(--accent-warm) 0%, var(--accent) 100%) !important;
        box-shadow: 0 16px 30px rgba(201, 111, 22, 0.22);
    }

    button[kind="secondary"] {
        border-radius: 14px !important;
        border: 1px solid var(--line-soft) !important;
        background: rgba(255, 255, 255, 0.82) !important;
        color: var(--ink-strong) !important;
    }

    button[kind] {
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }

    button[kind]:hover {
        transform: translateY(-1px);
        box-shadow: 0 14px 28px rgba(16, 40, 52, 0.12);
    }

    div[data-baseweb="base-input"] > div,
    div[data-baseweb="select"] > div {
        background: rgba(255, 255, 255, 0.82) !important;
        border: 1px solid var(--line-soft) !important;
        border-radius: 16px !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.72);
    }

    div[data-baseweb="select"] *,
    div[data-baseweb="base-input"] * {
        color: var(--ink-strong) !important;
    }

    div[data-baseweb="select"] input,
    div[data-baseweb="base-input"] input,
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {
        color: var(--ink-strong) !important;
        -webkit-text-fill-color: var(--ink-strong) !important;
    }

    div[data-baseweb="select"] svg {
        fill: var(--ink-strong) !important;
        color: var(--ink-strong) !important;
    }

    input[type="checkbox"],
    input[type="radio"] {
        accent-color: #2e8b57 !important;
    }

    [role="listbox"],
    [role="listbox"] *,
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] * {
        color: var(--ink-strong) !important;
    }

    [role="option"] {
        color: var(--ink-strong) !important;
        background: rgba(255, 255, 255, 0.98) !important;
    }

    [role="option"][aria-selected="true"] {
        background: rgba(15, 118, 110, 0.12) !important;
        color: var(--ink-strong) !important;
    }

    div[data-testid="stFileUploader"] section,
    section[data-testid="stFileUploadDropzone"],
    div[data-testid="stFileUploaderDropzone"] {
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.9), rgba(240, 246, 242, 0.78)) !important;
        border: 1.5px dashed rgba(15, 118, 110, 0.26) !important;
        border-radius: 22px !important;
    }

    div[data-testid="stDataFrame"],
    div[data-testid="stAlert"],
    div[data-testid="stExpander"],
    pre {
        border-radius: 18px !important;
        overflow: hidden;
    }

    div[data-testid="stDataFrame"],
    div[data-testid="stAlert"],
    div[data-testid="stExpander"] {
        border: 1px solid var(--line-soft);
        box-shadow: var(--shadow-soft);
    }

    div[data-testid="stImage"] img {
        border-radius: 22px;
        box-shadow: var(--shadow-soft);
    }

    label[data-testid="stWidgetLabel"] p {
        color: #273741;
        font-size: 0.88rem;
        font-weight: 600;
    }

    .footer-note {
        text-align: center;
        color: #2f3c46;
        font-size: 0.9rem;
        padding: 0.4rem 0 0.1rem;
    }

    @media (max-width: 900px) {
        .block-container {
            padding-top: 1.2rem;
        }

        .app-shell-hero {
            padding: 2rem 1.4rem 1.7rem;
        }

        .hero-chip-row {
            gap: 0.55rem;
        }

        .hero-chip {
            width: 100%;
            justify-content: space-between;
        }

        .mode-brief {
            padding: 1rem;
        }
    }
</style>
""", unsafe_allow_html=True)


# Resolve paths relative to this file so the app works on any machine
_HERE = os.path.dirname(os.path.abspath(__file__))

# Available datasets configuration
DATASETS = {
    "SUNRGB": {
        "json_path": r"C:\Users\shrut\OneDrive\Desktop\Intel_Realsense\Depth_Object_Real_time\MYSUN\info.json",
        "root_dir": r"C:\Users\shrut\OneDrive\Desktop\Intel_Realsense\Depth_Object_Real_time\MYSUN",
        "description": "SUNRGB Public Dataset — Indoor scenes with depth and object annotations",
        "model_checkpoint": os.path.join(_HERE, "models", "detector_ep0.pth"),
        "depth_source": "depth_anything",
    },
    "Custom Dataset": {
        "json_path": r"C:\Users\shrut\OneDrive\Desktop\Intel_Realsense\merged_dataset\metadata.json",
        "root_dir": r"C:\Users\shrut\OneDrive\Desktop\Intel_Realsense\merged_dataset",
        "description": "Custom SUNRGB Dataset — Hazardous objects annotations with metric sensor depth",
        "model_checkpoint": os.path.join(_HERE, "models", "detector_ep8.pth"),
        "depth_source": "sensor_mm",
        "depth_npy_dir": r"C:\Users\shrut\OneDrive\Desktop\Intel_Realsense\merged_dataset\depth_bfx",
    },
}
_DEPTH_ANYTHING_ROOT = os.path.join(_HERE, "Depth-Anything")
_DETECTOR_CHECKPOINT = os.path.join(_HERE, "models", "detector_ep0.pth")

MODE_META = {
    "Inference": {
        "summary": "Process a single image to review detections, depth estimation, latency, and per-object distance measurements.",
        "detail": "Use this section for detailed inspection of individual samples.",
    },
    "Live": {
        "summary": "Capture a camera frame and review proximity-aware safety alerts alongside the annotated depth output.",
        "detail": "Use this section for immediate scene capture and safety assessment.",
    },
    "Testing": {
        "summary": "Benchmark detection and depth performance on controlled sample counts and compare stored results across datasets.",
        "detail": "This section supports structured testing of precision, recall, depth error, and qualitative outputs.",
    },
    "Evaluate": {
        "summary": "Run a broader evaluation sweep to measure end-to-end pipeline performance on a selected dataset subset.",
        "detail": "Use this section for consolidated metrics that combine detection performance and depth accuracy.",
    },
    "About": {
        "summary": "Review the architecture, fusion strategy, scaling assumptions, and benchmark framing used in the system.",
        "detail": "This section documents the design decisions and methodological considerations behind the pipeline.",
    },
}


def clean_ui_text(text: str) -> str:
    """Normalize a few mojibake sequences used in UI strings."""
    return (
        str(text)
        .replace("â€”", "-")
        .replace("Â·", "·")
        .replace("â€™", "'")
        .replace("â€œ", '"')
        .replace("â€", '"')
    )


def _render_stat_cards(stats: list[tuple[str, str]] | None) -> str:
    """Build a small stat grid for intro cards."""
    if not stats:
        return ""

    stat_html = "".join(
        f"""
        <div class="page-stat">
            <span>{escape(str(label))}</span>
            <strong>{escape(str(value))}</strong>
        </div>
        """
        for label, value in stats
    )
    return f'<div class="page-intro-stats">{stat_html}</div>'


def render_app_hero(active_model: str, device_info: str, mode: str, tts_enabled: bool):
    """Render the main app hero banner."""
    mode_meta = MODE_META.get(mode, MODE_META["Inference"])
    chips = [
        ("Selected model", active_model),
        ("Voice alerts", "Enabled" if tts_enabled else "Disabled"),
        ("Current section", mode),
    ]
    chip_html = "".join(
        f"""
        <div class="hero-chip">
            <span>{escape(label)}</span>
            <strong>{escape(value)}</strong>
        </div>
        """
        for label, value in chips
    )
    description = (
        f"{clean_ui_text(DATASETS[active_model]['description'])}. "
        f"{mode_meta['summary']}"
    )

    st.markdown(
        f"""
        <section class="app-shell-hero">
            <p class="app-kicker">Monocular Depth Estimation and Object Detection</p>
            <h1>Depth and Object Detection Analysis System</h1>
            <p class="app-subtitle">{escape(description)}</p>
            <div class="hero-chip-row">{chip_html}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_mode_brief(mode: str):
    """Render a short explanation for the active workspace."""
    mode_meta = MODE_META.get(mode, MODE_META["Inference"])
    st.markdown(
        f"""
        <div class="mode-brief">
            <div>
                <p class="mode-brief-label">Selected Section</p>
                <h3>{escape(mode)}</h3>
            </div>
            <p>{escape(mode_meta['detail'])}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_intro(kicker: str, title: str, description: str,
                      stats: list[tuple[str, str]] | None = None):
    """Render a polished section intro block."""
    st.markdown(
        f"""
        <section class="page-intro">
            <p class="eyebrow">{escape(kicker)}</p>
            <h2>{escape(title)}</h2>
            <p>{escape(description)}</p>
            {_render_stat_cards(stats)}
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(kicker: str, title: str, description: str):
    """Render a centered empty-state card."""
    st.markdown(
        f"""
        <section class="empty-state">
            <p class="empty-eyebrow">{escape(kicker)}</p>
            <h3>{escape(title)}</h3>
            <p>{escape(description)}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

def _load_class_mapping(checkpoint_path: str) -> dict:
    """Load class mapping from JSON if available, else infer from checkpoint."""
    import json as _json

    # Try loading class_mapping.json next to the checkpoint
    mapping_path = os.path.join(os.path.dirname(checkpoint_path), "class_mapping.json")
    if os.path.exists(mapping_path):
        with open(mapping_path) as f:
            raw = _json.load(f)
        return {int(k): v for k, v in raw.items()}

    # Fallback: infer num_classes from checkpoint and use generic names
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    for key in state:
        if key.endswith("box_predictor.cls_score.bias"):
            num_classes = state[key].shape[0]
            mapping = {0: "background"}
            for i in range(1, num_classes):
                mapping[i] = f"class_{i}"
            return mapping
    raise RuntimeError("Cannot infer num_classes from checkpoint")


@st.cache_resource
def load_pipeline():
    """Load the pipeline using local model files (works on any OS)."""
    from src.pipeline import DepthDetectionPipeline, PipelineConfig

    # Prefer new trained model if it exists, fall back to original
    new_ckpt = os.path.join(_HERE, "models", "detector_new_best.pth")
    checkpoint = new_ckpt if os.path.exists(new_ckpt) else _DETECTOR_CHECKPOINT

    class_mapping = _load_class_mapping(checkpoint)

    config = PipelineConfig(
        depth_anything_root=_DEPTH_ANYTHING_ROOT,
        detector_checkpoint=checkpoint,
        encoder="vits",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    pipeline = DepthDetectionPipeline(config, class_mapping=class_mapping)
    return pipeline


@st.cache_resource
def load_pipeline_for_eval(dataset_name: str):
    """Load a pipeline configured for a specific dataset's model (cached per dataset)."""
    from src.pipeline import DepthDetectionPipeline, PipelineConfig
    from src.dataset import JointDataset

    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    ds_config = DATASETS[dataset_name]

    # Load dataset to get the correct class mapping
    dataset = JointDataset(ds_config["json_path"], ds_config["root_dir"])
    class_mapping = dataset.get_class_mapping()

    config = PipelineConfig(
        depth_anything_root=_DEPTH_ANYTHING_ROOT,
        detector_checkpoint=ds_config["model_checkpoint"],
        encoder="vits",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    pipeline = DepthDetectionPipeline(config, class_mapping=class_mapping)
    return pipeline


@st.cache_resource
def load_dataset(dataset_name: str):
    """Load a dataset by name (cached)."""
    from src.dataset import JointDataset, DatasetInfo

    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    ds_config = DATASETS[dataset_name]

    # Get optional depth configuration
    depth_npy_dir = ds_config.get("depth_npy_dir")
    depth_scale_mm = None
    if ds_config.get("depth_source") == "sensor_mm":
        depth_scale_mm = DEPTH_SCALE_FACTOR_SENSOR_MM  # 1000.0 for mm to meters

    dataset = JointDataset(
        ds_config["json_path"],
        ds_config["root_dir"],
        depth_npy_dir=depth_npy_dir,
        depth_scale_mm=depth_scale_mm
    )
    ds_info = DatasetInfo(dataset)

    return dataset, ds_info


def run_evaluation(pipeline, dataset, num_images: int, score_threshold: float, progress_placeholder):
    """
    Run evaluation on the dataset and return metrics.

    Args:
        pipeline: The depth-detection pipeline
        dataset: The dataset to evaluate on
        num_images: Number of images to evaluate
        score_threshold: Detection confidence threshold
        progress_placeholder: Streamlit placeholder for progress bar

    Returns:
        JointMetrics object with all computed metrics
    """
    from src.metrics import MetricsCalculator

    metrics_calc = MetricsCalculator(id_to_class=dataset.get_class_mapping())

    n = len(dataset)
    num_images = min(num_images, n)

    # Set random seed for reproducibility
    np.random.seed(42)
    indices = np.random.choice(n, size=num_images, replace=False)

    progress_bar = progress_placeholder.progress(0, text="Starting evaluation...")

    # Collect per-box pred vs gt pairs for scatter plot
    box_scatter_data = []  # list of (class_name, pred_depth, gt_depth)

    for i, idx in enumerate(indices):
        try:
            img_t, target = dataset[idx]
            depth_gt = target["depth"].squeeze().numpy()
            img_np = (img_t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)

            # Run pipeline
            results = pipeline.process_image(
                img_np, img_t, depth_gt,
                score_threshold=score_threshold
            )

            # Use depth_aligned (in GT scale via least-squares) for metrics,
            # NOT depth_normalized (which is 0-1 and meaningless for comparison).
            depth_pred = results["depth_aligned"]
            detections = results["detections"]

            # Add depth sample for metrics
            metrics_calc.add_depth_sample(depth_pred, depth_gt)

            # Add detection samples
            gt_boxes = target["boxes"].numpy()
            gt_labels = target["labels"].numpy()

            if len(detections) > 0:
                pred_boxes = np.array([d["box"] for d in detections])
                pred_scores = np.array([d["score"] for d in detections])
                pred_labels = np.array([d["label"] for d in detections])

                metrics_calc.add_detection_sample(
                    pred_boxes, pred_scores, pred_labels,
                    gt_boxes, gt_labels
                )

                # Add per-box depth samples using aligned depth (GT scale),
                # not normalized depth (0-1 range)
                H, W = depth_gt.shape
                class_mapping = dataset.get_class_mapping()
                for det in detections:
                    x1, y1, x2, y2 = [int(v) for v in det["box"]]
                    x1, x2 = np.clip([x1, x2], 0, W - 1)
                    y1, y2 = np.clip([y1, y2], 0, H - 1)
                    if x2 > x1 and y2 > y1:
                        crop_gt = depth_gt[y1:y2, x1:x2]
                        # Use median of valid GT pixels (non-zero) for robust comparison
                        valid_gt = crop_gt[crop_gt > 0]
                        if valid_gt.size > 0:
                            gt_val = float(np.median(valid_gt))
                            # Use mean_depth_raw (aligned to GT scale), not mean_depth (0-1)
                            pred_val = det["mean_depth_raw"]
                            metrics_calc.add_box_depth_sample(
                                det["label"],
                                pred_val,
                                gt_val
                            )
                            class_name = class_mapping.get(det["label"], str(det["label"]))
                            box_scatter_data.append((class_name, pred_val, gt_val))

            # Update progress
            progress = (i + 1) / num_images
            progress_bar.progress(progress, text=f"Evaluating... {i+1}/{num_images} images")

        except Exception as e:
            st.warning(f"Error processing sample {idx}: {e}")
            continue

    progress_bar.progress(1.0, text="Evaluation complete!")

    return metrics_calc.compute_metrics(), box_scatter_data


def _run_test_evaluation(pipeline, dataset, num_images, score_threshold,
                         test_scope, progress_placeholder, max_gallery=8):
    """
    Run test evaluation for the Testing page.
    Supports selective scope (detection/depth/both) and collects gallery samples.

    Returns:
        (JointMetrics, scatter_data, samples)
    """
    from src.metrics import MetricsCalculator

    metrics_calc = MetricsCalculator(id_to_class=dataset.get_class_mapping())
    n = len(dataset)
    num_images = min(num_images, n)

    np.random.seed(42)
    indices = np.random.choice(n, size=num_images, replace=False)

    progress_bar = progress_placeholder.progress(0, text="Starting tests...")
    scatter_data = []
    samples = []

    run_detection = test_scope in ("Both", "Detection Only")
    run_depth = test_scope in ("Both", "Depth Only")

    for i, idx in enumerate(indices):
        try:
            img_t, target = dataset[idx]
            depth_gt = target["depth"].squeeze().numpy()
            img_np = (img_t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)

            results = pipeline.process_image(
                img_np, img_t, depth_gt,
                score_threshold=score_threshold
            )

            depth_pred = results["depth_aligned"]
            detections = results["detections"]

            if run_depth:
                metrics_calc.add_depth_sample(depth_pred, depth_gt)

            if run_detection:
                gt_boxes = target["boxes"].numpy()
                gt_labels = target["labels"].numpy()
                if len(detections) > 0:
                    pred_boxes = np.array([d["box"] for d in detections])
                    pred_scores = np.array([d["score"] for d in detections])
                    pred_labels = np.array([d["label"] for d in detections])
                    metrics_calc.add_detection_sample(
                        pred_boxes, pred_scores, pred_labels,
                        gt_boxes, gt_labels
                    )

            if run_depth and len(detections) > 0:
                H, W = depth_gt.shape
                class_mapping = dataset.get_class_mapping()
                for det in detections:
                    x1, y1, x2, y2 = [int(v) for v in det["box"]]
                    x1, x2 = np.clip([x1, x2], 0, W - 1)
                    y1, y2 = np.clip([y1, y2], 0, H - 1)
                    if x2 > x1 and y2 > y1:
                        crop_gt = depth_gt[y1:y2, x1:x2]
                        valid_gt = crop_gt[crop_gt > 0]
                        if valid_gt.size > 0:
                            gt_val = float(np.median(valid_gt))
                            pred_val = det["mean_depth_raw"]
                            metrics_calc.add_box_depth_sample(det["label"], pred_val, gt_val)
                            class_name = class_mapping.get(det["label"], str(det["label"]))
                            scatter_data.append((class_name, pred_val, gt_val))

            # Collect gallery samples
            if len(samples) < max_gallery:
                annotated = draw_detections(img_np, detections)
                depth_vis = create_depth_colormap(results["depth_normalized"])
                depth_gt_vis = create_depth_colormap(depth_gt) if depth_gt is not None else None
                samples.append({
                    "image_path": target.get("image_path", f"sample_{idx}"),
                    "annotated": annotated,
                    "depth_pred": depth_vis,
                    "depth_gt": depth_gt_vis,
                    "detections": detections,
                })

            progress = (i + 1) / num_images
            progress_bar.progress(progress, text=f"Testing... {i+1}/{num_images}")

        except Exception as e:
            st.warning(f"Error on sample {idx}: {e}")
            continue

    progress_bar.progress(1.0, text="Tests complete!")
    return metrics_calc.compute_metrics(), scatter_data, samples


def load_sensor_depth_npy(npy_path: str) -> np.ndarray:
    """
    Load sensor depth from NPY file and convert to meters.

    Args:
        npy_path: Path to the .npy depth file (uint16 in millimeters)

    Returns:
        Depth map in meters (float32), with invalid values set to 0
    """
    if not os.path.exists(npy_path):
        return None

    depth_raw = np.load(npy_path)

    # Create mask for valid depth values
    # Invalid: 0 (no measurement) or 65535 (saturated)
    valid_mask = (depth_raw > 0) & (depth_raw < 65535)

    # Convert to meters
    depth_m = depth_raw.astype(np.float32) / DEPTH_SCALE_FACTOR_SENSOR_MM

    # Set invalid pixels to 0
    depth_m[~valid_mask] = 0.0

    return depth_m


def create_depth_colormap(depth_map: np.ndarray) -> np.ndarray:
    """Convert a depth map to a 3-channel grayscale visualization."""
    depth_map = np.asarray(depth_map, dtype=np.float32)
    finite_mask = np.isfinite(depth_map)

    if not finite_mask.any():
        return np.zeros((*depth_map.shape, 3), dtype=np.uint8)

    valid_depth = depth_map[finite_mask]
    d_min, d_max = valid_depth.min(), valid_depth.max()

    depth_norm = np.zeros_like(depth_map, dtype=np.float32)
    if d_max > d_min:
        depth_norm[finite_mask] = (depth_map[finite_mask] - d_min) / (d_max - d_min)

    gray = (depth_norm * 255).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


def convert_to_metric_depth(depth_raw: np.ndarray, depth_source: str = "depth_anything") -> np.ndarray:
    """
    Convert depth to metric depth (meters) based on the source type.

    Args:
        depth_raw: Raw depth array
        depth_source: Type of depth source:
            - "depth_anything": Model predictions (inverse depth, higher=closer)
            - "sensor_mm": Raw sensor depth in millimeters (direct, higher=farther)
            - "sensor_normalized": Already normalized 0-1 depth (no metric scale)

    Returns:
        Depth in meters
    """
    if depth_source == "sensor_mm":
        # Sensor depth in millimeters - direct conversion to meters
        depth_metric = depth_raw.astype(np.float32) / DEPTH_SCALE_FACTOR_SENSOR_MM
        # Clamp to reasonable range (0.1m to 20m)
        depth_metric = np.clip(depth_metric, 0.1, 20.0)
        return depth_metric

    elif depth_source == "sensor_normalized":
        # Normalized sensor depth (0-1), scale to approximate range
        return depth_raw * DEPTH_SCALE_FACTOR_INDOOR

    else:  # "depth_anything" or default
        # Depth-Anything outputs inverse relative depth (higher = closer)
        d_min, d_max = depth_raw.min(), depth_raw.max()
        if d_max > d_min:
            depth_norm = (depth_raw - d_min) / (d_max - d_min)
        else:
            return np.zeros_like(depth_raw)

        # Invert and scale (closer = smaller value, farther = larger)
        # Scale to approximate meters: 0.05m (5cm) to ~1.5m range for close objects
        depth_metric = (1.0 - depth_norm) * DEPTH_SCALE_FACTOR_INDOOR + 0.05
        return depth_metric


def draw_detections(img: np.ndarray, detections: list) -> np.ndarray:
    """Draw bounding boxes on image."""
    import cv2

    result = img.copy()
    colors = [
        (102, 126, 234), (118, 75, 162), (237, 100, 166),
        (78, 205, 196), (255, 179, 71), (119, 221, 119)
    ]

    for i, det in enumerate(detections):
        x1, y1, x2, y2 = [int(v) for v in det["box"]]
        color = colors[i % len(colors)]

        # Draw box
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)

        # Draw label
        label = f"{det['class_name']}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(result, (x1, y1 - th - 8), (x1 + tw + 8, y1), color, -1)
        cv2.putText(result, label, (x1 + 4, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return result


def render_evaluation_page():
    """Render the evaluation page."""
    render_page_intro(
        "Evaluation",
        "Assess pipeline performance on a selected dataset subset",
        "Generate a structured summary of depth and detection performance, then review the resulting charts and comparison tables.",
        stats=[
            ("Datasets", str(len(DATASETS))),
            ("Sweep size", "10-500"),
            ("Outputs", "Depth + detection"),
        ],
    )

    # Dataset selection
    col1, col2 = st.columns([1, 1])

    with col1:
        dataset_name = st.selectbox(
            "Select Dataset",
            options=list(DATASETS.keys()),
            help="Choose the dataset to evaluate on"
        )

        if dataset_name:
            st.caption(clean_ui_text(DATASETS[dataset_name]["description"]))
            model_path = DATASETS[dataset_name]["model_checkpoint"]
            st.caption(f"Model: {os.path.basename(model_path)}")

    with col2:
        num_images = st.slider(
            "Number of Images",
            min_value=10,
            max_value=500,
            value=50,
            step=10,
            help="Number of random images to evaluate"
        )

        score_threshold = st.slider(
            "Detection Threshold",
            min_value=0.1,
            max_value=0.9,
            value=0.5,
            step=0.1,
            help="Confidence threshold for object detection"
        )

    # Load dataset info
    try:
        dataset, ds_info = load_dataset(dataset_name)

        # Show dataset summary
        with st.expander("Dataset Information", expanded=False):
            info_col1, info_col2, info_col3, info_col4 = st.columns(4)
            with info_col1:
                st.metric("Total Samples", ds_info.num_samples)
            with info_col2:
                st.metric("Classes", ds_info.num_classes)
            with info_col3:
                st.metric("Total Annotations", ds_info.total_annotations)
            with info_col4:
                st.metric("Avg Annotations/Image", f"{ds_info.avg_annotations_per_image:.1f}")

            # Class distribution chart + table
            if ds_info.class_counts:
                ds_chart_col1, ds_chart_col2 = st.columns(2)

                with ds_chart_col1:
                    st.markdown("**Class Distribution:**")
                    sorted_classes = sorted(ds_info.class_counts.items(), key=lambda x: -x[1])
                    filtered = [(n, c) for n, c in sorted_classes if c > 0]
                    if filtered:
                        fig, ax = plt.subplots(figsize=(6, max(3, len(filtered) * 0.4)))
                        names = [n for n, c in filtered]
                        counts = [c for n, c in filtered]
                        colors_ds = plt.cm.viridis(np.linspace(0.2, 0.8, len(filtered)))
                        bars = ax.barh(names[::-1], counts[::-1], color=colors_ds)
                        ax.set_xlabel("Number of Annotations")
                        ax.set_title("Annotations per Class")
                        for bar, val in zip(bars, counts[::-1]):
                            ax.text(bar.get_width() + max(counts) * 0.02,
                                    bar.get_y() + bar.get_height()/2,
                                    f'{val}', va='center', fontsize=9)
                        ax.spines['top'].set_visible(False)
                        ax.spines['right'].set_visible(False)
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()

                with ds_chart_col2:
                    # Try to extract distance_m from raw dataset JSON for distance histogram
                    distances = []
                    class_distances = {}
                    for item in dataset.data:
                        for ann in item.get('annotations', []):
                            dist = ann.get('distance_m')
                            if dist is not None and dist > 0:
                                distances.append(float(dist))
                                cname = ann.get('classname', 'unknown')
                                if cname not in class_distances:
                                    class_distances[cname] = []
                                class_distances[cname].append(float(dist))

                    if distances:
                        st.markdown("**Distance Distribution (meters):**")
                        fig, ax = plt.subplots(figsize=(6, 4))
                        ax.hist(distances, bins=20, color='#667eea', edgecolor='white', alpha=0.8)
                        ax.axvline(np.mean(distances), color='red', linestyle='--', linewidth=1.5,
                                   label=f'Mean: {np.mean(distances):.2f}m')
                        ax.axvline(np.median(distances), color='orange', linestyle='--', linewidth=1.5,
                                   label=f'Median: {np.median(distances):.2f}m')
                        ax.set_xlabel("Distance (meters)")
                        ax.set_ylabel("Count")
                        ax.set_title("Object Distance Distribution")
                        ax.legend(fontsize=9)
                        ax.spines['top'].set_visible(False)
                        ax.spines['right'].set_visible(False)
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()

                        # Per-class distance range
                        if class_distances:
                            st.markdown("**Per-Class Distance Range:**")
                            range_data = []
                            for cname in sorted(class_distances.keys()):
                                dists = class_distances[cname]
                                range_data.append({
                                    "Class": cname,
                                    "Min (m)": f"{min(dists):.2f}",
                                    "Max (m)": f"{max(dists):.2f}",
                                    "Mean (m)": f"{np.mean(dists):.2f}",
                                    "Count": len(dists),
                                })
                            st.dataframe(pd.DataFrame(range_data), use_container_width=True, hide_index=True)
                    else:
                        # Fallback to table if no distance data
                        st.markdown("**Class Distribution:**")
                        class_df = pd.DataFrame([
                            {"Class": name, "Count": count}
                            for name, count in sorted(ds_info.class_counts.items(), key=lambda x: -x[1])
                            if count > 0
                        ])
                        st.dataframe(class_df, use_container_width=True, hide_index=True)

    except Exception as e:
        st.error(f"Failed to load dataset: {e}")
        return

    st.markdown("---")

    # Run evaluation button
    if st.button("Run Evaluation", type="primary", use_container_width=True):
        progress_placeholder = st.empty()

        with st.spinner("Loading model for evaluation..."):
            try:
                eval_pipeline = load_pipeline_for_eval(dataset_name)
            except Exception as e:
                st.error(f"Failed to load model: {e}")
                return

        with st.spinner("Running evaluation..."):
            try:
                metrics, box_scatter_data = run_evaluation(
                    eval_pipeline, dataset, num_images, score_threshold, progress_placeholder
                )

                # Store metrics in session state for display
                st.session_state["eval_metrics"] = metrics
                st.session_state["eval_num_images"] = num_images
                st.session_state["eval_threshold"] = score_threshold
                st.session_state["eval_scatter_data"] = box_scatter_data

            except Exception as e:
                st.error(f"Evaluation failed: {e}")
                import traceback
                st.code(traceback.format_exc())
                return

    # Display results if available
    if "eval_metrics" not in st.session_state:
        render_empty_state(
            "Evaluation Pending",
            "Run an evaluation to populate the results section",
            "Select a dataset, choose the sample count, and run the evaluation to generate metrics, charts, and benchmark tables.",
        )
        return

    if "eval_metrics" in st.session_state:
        metrics = st.session_state["eval_metrics"]

        st.markdown("---")
        st.markdown("## Evaluation Results")
        st.caption(f"Evaluated on {st.session_state.get('eval_num_images', 'N/A')} images with threshold {st.session_state.get('eval_threshold', 'N/A')}")

        # Main metrics tabs
        results_tab1, results_tab2, results_tab3, results_tab4, results_tab5 = st.tabs([
            "Depth Metrics", "Detection Metrics", "Per-Class Analysis", "Charts", "Benchmark Comparison"
        ])

        # Tab 1: Depth Metrics
        with results_tab1:
            d = metrics.depth_metrics

            st.markdown("#### Error Metrics (lower is better)")
            err_col1, err_col2, err_col3, err_col4 = st.columns(4)
            with err_col1:
                st.metric("MAE", f"{d.mae:.4f}")
            with err_col2:
                st.metric("RMSE", f"{d.rmse:.4f}")
            with err_col3:
                st.metric("Abs Rel", f"{d.abs_rel:.4f}")
            with err_col4:
                st.metric("Sq Rel", f"{d.sq_rel:.4f}")

            st.markdown("#### Accuracy Thresholds (higher is better)")
            delta_col1, delta_col2, delta_col3 = st.columns(3)
            with delta_col1:
                st.metric("δ < 1.25", f"{d.delta_1*100:.1f}%")
            with delta_col2:
                st.metric("δ < 1.25²", f"{d.delta_2*100:.1f}%")
            with delta_col3:
                st.metric("δ < 1.25³", f"{d.delta_3*100:.1f}%")

            st.metric("Samples Evaluated", d.num_samples)

            # Per-box depth metrics
            if metrics.num_valid_boxes > 0:
                st.markdown("#### Per-Box Depth Metrics")
                box_col1, box_col2, box_col3 = st.columns(3)
                with box_col1:
                    st.metric("Per-Box MAE", f"{metrics.per_box_depth_mae:.4f}")
                with box_col2:
                    st.metric("Per-Box RMSE", f"{metrics.per_box_depth_rmse:.4f}")
                with box_col3:
                    st.metric("Valid Boxes", metrics.num_valid_boxes)

        # Tab 2: Detection Metrics
        with results_tab2:
            det = metrics.detection_metrics

            st.markdown("#### Detection Performance")
            perf_col1, perf_col2 = st.columns(2)
            with perf_col1:
                st.metric("Precision", f"{det.precision*100:.1f}%")
            with perf_col2:
                st.metric("Recall", f"{det.recall*100:.1f}%")

            st.markdown("#### Detection Counts")
            cnt_col1, cnt_col2, cnt_col3 = st.columns(3)
            with cnt_col1:
                st.metric("Total Detections", det.num_detections)
            with cnt_col2:
                st.metric("True Positives", det.num_true_positives)
            with cnt_col3:
                st.metric("False Positives", det.num_false_positives)

        # Tab 3: Per-Class Analysis
        with results_tab3:
            if metrics.per_class_depth_mae:
                st.markdown("#### Per-Class Depth MAE")
                class_mae_df = pd.DataFrame([
                    {"Class": name, "MAE": f"{mae:.4f}"}
                    for name, mae in sorted(metrics.per_class_depth_mae.items(), key=lambda x: x[1])
                ])
                st.dataframe(class_mae_df, use_container_width=True, hide_index=True)
            else:
                st.info("No per-class depth metrics available.")

        # Tab 4: Charts
        with results_tab4:
            d = metrics.depth_metrics

            # Row 1: Error metrics bar chart + Accuracy thresholds bar chart
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                st.markdown("#### Depth Error Metrics")
                fig, ax = plt.subplots(figsize=(6, 4))
                error_names = ['MAE', 'RMSE', 'Abs Rel', 'Sq Rel']
                error_vals = [d.mae, d.rmse, d.abs_rel, d.sq_rel]
                colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
                bars = ax.bar(error_names, error_vals, color=colors)
                ax.set_ylabel("Error Value (lower is better)")
                ax.set_title("Depth Estimation Errors")
                for bar, val in zip(bars, error_vals):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(error_vals)*0.02,
                            f'{val:.4f}', ha='center', fontsize=9)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            with chart_col2:
                st.markdown("#### Accuracy Thresholds")
                fig, ax = plt.subplots(figsize=(6, 4))
                threshold_names = ['δ < 1.25', 'δ < 1.25²', 'δ < 1.25³']
                threshold_vals = [d.delta_1 * 100, d.delta_2 * 100, d.delta_3 * 100]
                t_colors = ['#27ae60', '#2ecc71', '#a9dfbf']
                bars = ax.bar(threshold_names, threshold_vals, color=t_colors)
                ax.set_ylabel("Percentage (%)")
                ax.set_title("Depth Accuracy Thresholds (higher is better)")
                ax.set_ylim(0, 105)
                for bar, val in zip(bars, threshold_vals):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                            f'{val:.1f}%', ha='center', fontsize=10, fontweight='bold')
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            # Row 2: Predicted vs GT scatter plot
            scatter_data = st.session_state.get("eval_scatter_data", [])
            if scatter_data:
                st.markdown("---")
                st.markdown("#### Predicted vs Ground Truth Depth (Per Object)")
                fig, ax = plt.subplots(figsize=(8, 6))

                # Color by class
                class_names_unique = sorted(set(s[0] for s in scatter_data))
                cmap = plt.cm.get_cmap('tab10', max(len(class_names_unique), 1))
                class_to_color = {name: cmap(i) for i, name in enumerate(class_names_unique)}

                for cls_name in class_names_unique:
                    pts = [(p, g) for c, p, g in scatter_data if c == cls_name]
                    preds = [p for p, g in pts]
                    gts = [g for p, g in pts]
                    ax.scatter(gts, preds, c=[class_to_color[cls_name]], label=cls_name, alpha=0.7, s=50, edgecolors='white', linewidths=0.5)

                # Perfect prediction line
                all_vals = [g for _, _, g in scatter_data] + [p for _, p, _ in scatter_data]
                vmin, vmax = min(all_vals), max(all_vals)
                margin = (vmax - vmin) * 0.05
                line_range = [max(0, vmin - margin), vmax + margin]
                ax.plot(line_range, line_range, 'k--', alpha=0.5, label='Perfect prediction')

                ax.set_xlabel("Ground Truth Depth (meters)", fontsize=12)
                ax.set_ylabel("Predicted Depth (aligned, meters)", fontsize=12)
                ax.set_title("Per-Object Depth: Predicted vs Ground Truth", fontsize=13, fontweight='bold')
                ax.legend(fontsize=9, loc='upper left')
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.set_aspect('equal', adjustable='datalim')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

                st.caption("Points on the dashed line = perfect prediction. Deviation from the line = depth error.")

            # Row 3: Per-class depth MAE bar chart
            if metrics.per_class_depth_mae:
                st.markdown("---")
                st.markdown("#### Per-Class Depth MAE")
                fig, ax = plt.subplots(figsize=(10, max(3, len(metrics.per_class_depth_mae) * 0.5)))
                class_names_sorted = list(metrics.per_class_depth_mae.keys())
                class_mae_sorted = list(metrics.per_class_depth_mae.values())
                colors_cls = plt.cm.magma(np.linspace(0.2, 0.8, len(class_names_sorted)))
                bars = ax.barh(class_names_sorted, class_mae_sorted, color=colors_cls)
                ax.set_xlabel("Mean Absolute Error (depth)")
                ax.set_title("Depth Error by Object Class")
                for bar, val in zip(bars, class_mae_sorted):
                    ax.text(bar.get_width() + max(class_mae_sorted) * 0.02,
                            bar.get_y() + bar.get_height()/2,
                            f'{val:.4f}', va='center', fontsize=9)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            # Row 4: Detection precision vs recall summary
            det = metrics.detection_metrics
            if det.num_detections > 0:
                st.markdown("---")
                st.markdown("#### Detection Summary")
                det_chart_col1, det_chart_col2 = st.columns(2)

                with det_chart_col1:
                    fig, ax = plt.subplots(figsize=(5, 4))
                    pr_names = ['Precision', 'Recall']
                    pr_vals = [det.precision * 100, det.recall * 100]
                    pr_colors = ['#3498db', '#e67e22']
                    bars = ax.bar(pr_names, pr_vals, color=pr_colors, width=0.5)
                    ax.set_ylabel("Percentage (%)")
                    ax.set_title("Detection Precision & Recall")
                    ax.set_ylim(0, 105)
                    for bar, val in zip(bars, pr_vals):
                        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                                f'{val:.1f}%', ha='center', fontsize=11, fontweight='bold')
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()

                with det_chart_col2:
                    fig, ax = plt.subplots(figsize=(5, 4))
                    count_names = ['True Positives', 'False Positives']
                    count_vals = [det.num_true_positives, det.num_false_positives]
                    count_colors = ['#27ae60', '#e74c3c']
                    bars = ax.bar(count_names, count_vals, color=count_colors, width=0.5)
                    ax.set_ylabel("Count")
                    ax.set_title("Detection Counts")
                    for bar, val in zip(bars, count_vals):
                        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(count_vals)*0.02,
                                f'{val}', ha='center', fontsize=11, fontweight='bold')
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()

        # Tab 5: Benchmark Comparison
        with results_tab5:
            st.markdown("#### Our Method vs Related Work (NYUv2 Benchmark)")
            st.caption("Values from published papers. Our method uses Depth-Anything ViT-S backbone.")

            # Benchmark data from docs/04_comparison_with_related_work.md
            benchmark_methods = [
                "Ours (DA ViT-S)", "MiDaS v3.1", "ZoeDepth",
                "AdaBins", "MonoDepth2", "BTS"
            ]
            benchmark_absrel = [0.043, 0.048, 0.075, 0.103, 0.115, 0.110]
            benchmark_delta1 = [98.1, 98.0, 95.5, 90.3, 87.7, 88.5]

            bench_col1, bench_col2 = st.columns(2)

            with bench_col1:
                fig, ax = plt.subplots(figsize=(7, 5))
                x_pos = np.arange(len(benchmark_methods))
                colors_bench = ['#667eea' if i == 0 else '#bdc3c7' for i in range(len(benchmark_methods))]
                bars = ax.bar(x_pos, benchmark_absrel, color=colors_bench, width=0.6)
                ax.set_xticks(x_pos)
                ax.set_xticklabels(benchmark_methods, rotation=30, ha='right', fontsize=9)
                ax.set_ylabel("AbsRel (lower is better)")
                ax.set_title("Absolute Relative Error on NYUv2", fontweight='bold')
                for bar, val in zip(bars, benchmark_absrel):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                            f'{val:.3f}', ha='center', fontsize=9, fontweight='bold')
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            with bench_col2:
                fig, ax = plt.subplots(figsize=(7, 5))
                colors_bench2 = ['#667eea' if i == 0 else '#bdc3c7' for i in range(len(benchmark_methods))]
                bars = ax.bar(x_pos, benchmark_delta1, color=colors_bench2, width=0.6)
                ax.set_xticks(x_pos)
                ax.set_xticklabels(benchmark_methods, rotation=30, ha='right', fontsize=9)
                ax.set_ylabel("δ < 1.25 (%)")
                ax.set_title("Accuracy (δ < 1.25) on NYUv2", fontweight='bold')
                ax.set_ylim(80, 102)
                for bar, val in zip(bars, benchmark_delta1):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                            f'{val:.1f}%', ha='center', fontsize=9, fontweight='bold')
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            # Comparison table
            st.markdown("---")
            st.markdown("#### Full Method Comparison")
            comparison_df = pd.DataFrame({
                "Method": ["Ours (Depth-Anything ViT-S)", "MiDaS v3.1 (BEiT-L)", "ZoeDepth",
                           "UniDepth", "Metric3D v2", "AdaBins", "MonoDepth2", "BTS", "Depth Pro"],
                "Year": [2024, 2023, 2023, 2024, 2024, 2021, 2019, 2019, 2024],
                "Output Type": ["Relative", "Relative", "Metric", "Metric", "Metric",
                                "Metric", "Relative", "Metric", "Metric"],
                "NYUv2 AbsRel": ["0.043", "0.048", "0.075", "--", "Best",
                                 "0.103", "0.115", "0.110", "--"],
                "NYUv2 δ<1.25": ["98.1%", "98.0%", "95.5%", "--", "Best",
                                  "90.3%", "87.7%", "88.5%", "--"],
                "Scale Solution": ["Linear align + sensor", "None (relative)", "Metric bins",
                                   "Camera repr.", "Canonical camera", "Adaptive bins",
                                   "None (self-supervised)", "Local planar", "Focal length est."],
            })
            st.dataframe(comparison_df, use_container_width=True, hide_index=True)

            st.markdown("""
            **Key takeaway:** Depth-Anything achieves the lowest AbsRel (0.043) and highest
            accuracy threshold (98.1%) among methods with published NYUv2 results, but outputs
            *relative* depth. Our pipeline addresses this through linear alignment when ground
            truth is available, and calibrated scale factors for inference.
            """)

        # Clear results button
        st.markdown("---")
        if st.button("Clear Results"):
            for key in ["eval_metrics", "eval_num_images", "eval_threshold", "eval_scatter_data"]:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()


def _render_comparison_tab():
    """Render side-by-side comparison of saved test results for two datasets."""
    compare = st.session_state.get("test_compare_results", {})
    if len(compare) < 2:
        st.info("Save results for both **SUNRGB** and **Custom Dataset** using the button below the results, then they'll appear here.")
        if compare:
            st.caption(f"Currently saved: {', '.join(compare.keys())}. Run & save the other dataset to compare.")
        return

    datasets = list(compare.keys())
    st.markdown(f"#### {datasets[0]}  vs  {datasets[1]}")

    # Build comparison table
    rows = []
    for ds_name in datasets:
        res = compare[ds_name]
        m = res["metrics"]
        d = m.depth_metrics
        det = m.detection_metrics
        f1 = 2 * det.precision * det.recall / (det.precision + det.recall + 1e-8)
        rows.append({
            "Dataset": ds_name,
            "Samples Tested": res["n"],
            "Precision": f"{det.precision * 100:.1f}%",
            "Recall": f"{det.recall * 100:.1f}%",
            "F1 Score": f"{f1 * 100:.1f}%",
            "TP": det.num_true_positives,
            "FP": det.num_false_positives,
            "Depth MAE": f"{d.mae:.4f}",
            "Depth RMSE": f"{d.rmse:.4f}",
            "Abs Rel": f"{d.abs_rel:.4f}",
            "δ<1.25": f"{d.delta_1 * 100:.1f}%",
            "δ<1.25²": f"{d.delta_2 * 100:.1f}%",
            "δ<1.25³": f"{d.delta_3 * 100:.1f}%",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("---")

    # Side-by-side bar charts
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("**Detection: Precision / Recall / F1**")
        fig, ax = plt.subplots(figsize=(6, 4))
        x = np.arange(3)
        width = 0.35
        colors_ds = ['#667eea', '#f39c12']
        for j, ds_name in enumerate(datasets):
            m = compare[ds_name]["metrics"]
            det = m.detection_metrics
            f1 = 2 * det.precision * det.recall / (det.precision + det.recall + 1e-8)
            vals = [det.precision * 100, det.recall * 100, f1 * 100]
            offset = (j - 0.5) * width
            bars = ax.bar(x + offset, vals, width, label=ds_name, color=colors_ds[j], alpha=0.85)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                        f'{val:.0f}%', ha='center', fontsize=8, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(['Precision', 'Recall', 'F1'])
        ax.set_ylabel("Percentage (%)")
        ax.set_ylim(0, 115)
        ax.legend(fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with chart_col2:
        st.markdown("**Depth: Error Metrics (lower is better)**")
        fig, ax = plt.subplots(figsize=(6, 4))
        x = np.arange(3)
        for j, ds_name in enumerate(datasets):
            m = compare[ds_name]["metrics"]
            d = m.depth_metrics
            vals = [d.mae, d.rmse, d.abs_rel]
            offset = (j - 0.5) * width
            bars = ax.bar(x + offset, vals, width, label=ds_name, color=colors_ds[j], alpha=0.85)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(vals) * 0.02,
                        f'{val:.3f}', ha='center', fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(['MAE', 'RMSE', 'Abs Rel'])
        ax.set_ylabel("Error")
        ax.legend(fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    st.markdown("**Depth Accuracy Thresholds (higher is better)**")
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(3)
    for j, ds_name in enumerate(datasets):
        m = compare[ds_name]["metrics"]
        d = m.depth_metrics
        vals = [d.delta_1 * 100, d.delta_2 * 100, d.delta_3 * 100]
        offset = (j - 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=ds_name, color=colors_ds[j], alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f'{val:.1f}%', ha='center', fontsize=9, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['δ < 1.25', 'δ < 1.25²', 'δ < 1.25³'])
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 115)
    ax.legend(fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    if st.button("Clear Comparison", key="clear_comparison"):
        st.session_state.pop("test_compare_results", None)
        st.rerun()


def render_testing_page():
    """Dedicated test bench for FasterRCNN detection and depth estimation accuracy."""
    render_page_intro(
        "Testing and Evaluation",
        "Review detection and depth performance on selected samples",
        "Choose a dataset, enter a sample count, and run a consolidated evaluation with simplified results and sample visualizations.",
        stats=[
            ("Sample range", "10-200"),
            ("Outputs", "Graphs + gallery"),
            ("Datasets", str(len(DATASETS))),
        ],
    )

    cfg_col1, cfg_col2 = st.columns([1.1, 0.9])
    with cfg_col1:
        dataset_name = st.selectbox(
            "Dataset",
            options=list(DATASETS.keys()),
            help="Select the dataset to evaluate",
            key="test_dataset_select_simple",
        )
        ds_cfg = DATASETS[dataset_name]
        badge = "Public" if dataset_name == "SUNRGB" else "Custom"
        st.caption(f"{badge} dataset")

    with cfg_col2:
        test_scope = st.radio(
            "What to Evaluate",
            options=["Both", "Detection Only", "Depth Only"],
            horizontal=True,
            key="test_scope_radio_simple",
        )

    try:
        dataset, ds_info = load_dataset(dataset_name)
    except Exception as e:
        st.error(f"Failed to load dataset: {e}")
        return

    requested_n = st.number_input(
        "Number of Samples",
        min_value=10,
        max_value=200,
        value=min(50, len(dataset)),
        step=10,
        key="test_sample_size_simple",
    )
    actual_n = min(int(requested_n), len(dataset))

    stat_cols = st.columns(4)
    with stat_cols[0]:
        st.metric("Dataset Samples", ds_info.num_samples)
    with stat_cols[1]:
        st.metric("Selected Samples", actual_n)
    with stat_cols[2]:
        st.metric("Classes", ds_info.num_classes)
    with stat_cols[3]:
        st.metric("Annotations", ds_info.total_annotations)

    st.markdown("---")
    run_col, clear_col = st.columns([4, 1])
    with run_col:
        run_clicked = st.button("Run Evaluation", type="primary", use_container_width=True, key="test_run_btn_simple")
    with clear_col:
        if st.button("Clear", use_container_width=True, key="test_clear_btn_simple"):
            for k in list(st.session_state.keys()):
                if k.startswith("test_result_") or k == "test_compare_results":
                    del st.session_state[k]
            st.rerun()

    if run_clicked:
        progress_ph = st.empty()
        with st.spinner("Loading model..."):
            try:
                test_pipeline = load_pipeline_for_eval(dataset_name)
            except Exception as e:
                st.error(f"Failed to load model: {e}")
                return

        with st.spinner(f"Running evaluation on {actual_n} samples..."):
            try:
                metrics, _, samples = _run_test_evaluation(
                    test_pipeline, dataset, actual_n, 0.5, test_scope, progress_ph, max_gallery=8
                )
                st.session_state["test_result_metrics"] = metrics
                st.session_state["test_result_samples"] = samples
                st.session_state["test_result_scope"] = test_scope
                st.session_state["test_result_dataset"] = dataset_name
                st.session_state["test_result_n"] = actual_n
            except Exception as e:
                st.error(f"Evaluation failed: {e}")
                import traceback
                st.code(traceback.format_exc())
                return

    if "test_result_metrics" not in st.session_state:
        render_empty_state(
            "Results Pending",
            "Run the evaluation to populate this section",
            "This section will display simplified detection and depth results together with a small qualitative gallery.",
        )
        return

    metrics = st.session_state["test_result_metrics"]
    samples = st.session_state["test_result_samples"]
    scope = st.session_state["test_result_scope"]
    result_dataset = st.session_state["test_result_dataset"]
    result_n = st.session_state["test_result_n"]

    st.markdown("---")
    st.markdown(f"## Results - {result_dataset}")
    st.caption(f"{result_n} samples | scope: {scope}")

    tab_labels = []
    if scope in ("Both", "Detection Only"):
        tab_labels.append("Detection")
    if scope in ("Both", "Depth Only"):
        tab_labels.append("Depth")
    tab_labels.append("Sample Gallery")
    compare_store = st.session_state.get("test_compare_results", {})
    if len(compare_store) >= 1:
        tab_labels.append("Comparison")

    created_tabs = st.tabs(tab_labels)
    tab_map = {label: tab for label, tab in zip(tab_labels, created_tabs)}

    if "Detection" in tab_map:
        with tab_map["Detection"]:
            det = metrics.detection_metrics
            f1 = 2 * det.precision * det.recall / (det.precision + det.recall + 1e-8)

            graph_col1, graph_col2 = st.columns(2)
            with graph_col1:
                fig, ax = plt.subplots(figsize=(5, 4))
                names = ["Precision", "Recall", "F1"]
                vals = [det.precision * 100, det.recall * 100, f1 * 100]
                bars = ax.bar(names, vals, color=["#0f766e", "#38b2ac", "#81e6d9"], width=0.55)
                ax.set_ylim(0, 115)
                ax.set_ylabel("Percentage (%)")
                ax.set_title("Detection Metrics")
                for bar, val in zip(bars, vals):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                            f"{val:.1f}%", ha="center", fontsize=10, fontweight="bold")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            with graph_col2:
                fig, ax = plt.subplots(figsize=(5, 4))
                count_vals = [det.num_true_positives, det.num_false_positives]
                bars = ax.bar(["True Positives", "False Positives"], count_vals,
                              color=["#0f766e", "#9bd4cc"], width=0.55)
                ax.set_ylabel("Count")
                ax.set_title("Detection Counts")
                max_cv = max(count_vals) if max(count_vals) > 0 else 1
                for bar, val in zip(bars, count_vals):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max_cv * 0.02,
                            f"{val}", ha="center", fontsize=10, fontweight="bold")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

    if "Depth" in tab_map:
        with tab_map["Depth"]:
            d = metrics.depth_metrics
            st.metric("MAE", f"{d.mae:.4f}")

            fig, ax = plt.subplots(figsize=(4, 4))
            bars = ax.bar(["MAE"], [d.mae], color=["#38b2ac"], width=0.5)
            ax.set_ylabel("Error")
            ax.set_title("Depth Error")
            max_val = d.mae if d.mae > 0 else 1
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max_val * 0.03,
                        f"{d.mae:.4f}", ha="center", fontsize=10, fontweight="bold")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    with tab_map["Sample Gallery"]:
        if not samples:
            st.info("No samples collected. Run the evaluation to populate the gallery.")
        else:
            st.markdown(f"#### Sample Visualizations - {len(samples)} images")
            for i, sample in enumerate(samples):
                img_label = os.path.basename(str(sample.get("image_path", f"sample_{i+1}")))
                with st.expander(f"Sample {i + 1} - {img_label}", expanded=(i == 0)):
                    g1, g2, g3 = st.columns(3)
                    with g1:
                        st.markdown("**RGB + Detections**")
                        if sample.get("annotated") is not None:
                            st.image(sample["annotated"], use_container_width=True)
                    with g2:
                        st.markdown("**Predicted Depth**")
                        if sample.get("depth_pred") is not None:
                            st.image(sample["depth_pred"], use_container_width=True)
                    with g3:
                        st.markdown("**Ground Truth Depth**")
                        if sample.get("depth_gt") is not None:
                            st.image(sample["depth_gt"], use_container_width=True)

    if "Comparison" in tab_map:
        with tab_map["Comparison"]:
            _render_comparison_tab()

    st.markdown("---")
    save_col, info_col = st.columns([1, 2])
    with save_col:
        if st.button("Save for Comparison", key="test_save_compare_simple", use_container_width=True):
            compare_store = st.session_state.get("test_compare_results", {})
            compare_store[result_dataset] = {
                "metrics": metrics,
                "n": result_n,
                "scope": scope,
            }
            st.session_state["test_compare_results"] = compare_store
            st.rerun()
    with info_col:
        saved = st.session_state.get("test_compare_results", {})
        if saved:
            st.caption(f"Saved: {', '.join(saved.keys())}")

    return
    render_page_intro(
        "Testing and Benchmarking",
        "Benchmark detection and depth performance on controlled sample sets",
        "Use fixed sample sizes to evaluate Faster R-CNN and depth estimation quality, then compare saved results across datasets.",
        stats=[
            ("Presets", "10-200"),
            ("Compare", "2 datasets"),
            ("Gallery", "8 samples"),
        ],
    )

    # ── Configuration ────────────────────────────────────────────────────────
    cfg_col1, cfg_col2 = st.columns([1, 1])

    with cfg_col1:
        dataset_name = st.selectbox(
            "Dataset",
            options=list(DATASETS.keys()),
            help="Select which dataset to run tests on",
            key="test_dataset_select"
        )
        ds_cfg = DATASETS[dataset_name]
        badge = "Public" if dataset_name == "SUNRGB" else "Custom"
        st.caption(f"**{badge}** — {ds_cfg['description']}")
        st.caption(f"Model: `{os.path.basename(ds_cfg['model_checkpoint'])}`")

    with cfg_col2:
        test_scope = st.radio(
            "What to Test",
            options=["Both", "Detection Only", "Depth Only"],
            horizontal=True,
            key="test_scope_radio"
        )
        score_threshold = st.slider(
            "Detection Threshold", 0.1, 0.9, 0.5, 0.05,
            help="Confidence cutoff for Faster R-CNN",
            key="test_score_threshold"
        )

    # ── Sample size ──────────────────────────────────────────────────────────
    st.markdown("**Sample Size**")
    preset_cols = st.columns([1, 1, 1, 1, 1, 2])
    preset_sizes = [10, 25, 50, 100, 200]

    if "test_sample_size" not in st.session_state:
        st.session_state["test_sample_size"] = 50

    for i, size in enumerate(preset_sizes):
        with preset_cols[i]:
            is_active = st.session_state["test_sample_size"] == size
            btn_type = "primary" if is_active else "secondary"
            if st.button(str(size), key=f"test_preset_{size}", type=btn_type, use_container_width=True):
                st.session_state["test_sample_size"] = size
                st.rerun()

    with preset_cols[5]:
        custom_n = st.number_input(
            "Custom", min_value=5, max_value=500,
            value=st.session_state["test_sample_size"],
            step=5, label_visibility="visible", key="test_custom_n"
        )
        if custom_n != st.session_state["test_sample_size"]:
            st.session_state["test_sample_size"] = int(custom_n)

    num_images = st.session_state["test_sample_size"]

    st.markdown("---")

    # ── Dataset info ─────────────────────────────────────────────────────────
    try:
        dataset, ds_info = load_dataset(dataset_name)
    except Exception as e:
        st.error(f"Failed to load dataset: {e}")
        return

    actual_n = min(num_images, len(dataset))
    stat_cols = st.columns(4)
    with stat_cols[0]: st.metric("Dataset Samples", ds_info.num_samples)
    with stat_cols[1]: st.metric("Will Test", actual_n)
    with stat_cols[2]: st.metric("Classes", ds_info.num_classes)
    with stat_cols[3]: st.metric("Total Annotations", ds_info.total_annotations)

    st.markdown("---")

    # ── Run / Clear buttons ───────────────────────────────────────────────────
    run_col, clear_col = st.columns([4, 1])
    with run_col:
        run_clicked = st.button("Run Tests", type="primary", use_container_width=True, key="test_run_btn")
    with clear_col:
        if st.button("Clear", use_container_width=True, key="test_clear_btn"):
            for k in list(st.session_state.keys()):
                if k.startswith("test_result_"):
                    del st.session_state[k]
            st.rerun()

    if run_clicked:
        progress_ph = st.empty()
        with st.spinner("Loading model..."):
            try:
                test_pipeline = load_pipeline_for_eval(dataset_name)
            except Exception as e:
                st.error(f"Failed to load model: {e}")
                return

        with st.spinner(f"Running {test_scope} tests on {actual_n} samples..."):
            try:
                metrics, scatter_data, samples = _run_test_evaluation(
                    test_pipeline, dataset, actual_n, score_threshold,
                    test_scope, progress_ph, max_gallery=8
                )
                st.session_state["test_result_metrics"] = metrics
                st.session_state["test_result_scatter"] = scatter_data
                st.session_state["test_result_samples"] = samples
                st.session_state["test_result_scope"] = test_scope
                st.session_state["test_result_dataset"] = dataset_name
                st.session_state["test_result_n"] = actual_n
                st.session_state["test_result_threshold"] = score_threshold
            except Exception as e:
                st.error(f"Test run failed: {e}")
                import traceback
                st.code(traceback.format_exc())
                return

    # ── Results display ───────────────────────────────────────────────────────
    if "test_result_metrics" not in st.session_state:
        render_empty_state(
            "Results Pending",
            "Run the benchmark to populate this section",
            "This section will display detection accuracy, depth quality, saved comparisons, and a compact qualitative gallery after the test completes.",
        )
        return

    metrics = st.session_state["test_result_metrics"]
    scatter_data = st.session_state["test_result_scatter"]
    samples = st.session_state["test_result_samples"]
    scope = st.session_state["test_result_scope"]
    result_dataset = st.session_state["test_result_dataset"]
    result_n = st.session_state["test_result_n"]
    result_threshold = st.session_state["test_result_threshold"]

    st.markdown("---")
    st.markdown(f"## Results — {result_dataset}")
    st.caption(f"{result_n} samples · threshold {result_threshold} · scope: {scope}")

    # Build tab list dynamically based on scope
    tab_labels = []
    if scope in ("Both", "Detection Only"):
        tab_labels.append("Detection")
    if scope in ("Both", "Depth Only"):
        tab_labels.append("Depth")
    tab_labels.append("Sample Gallery")
    compare_store = st.session_state.get("test_compare_results", {})
    if len(compare_store) >= 1:
        tab_labels.append("Comparison")

    created_tabs = st.tabs(tab_labels)
    tab_map = {label: tab for label, tab in zip(tab_labels, created_tabs)}

    # ── Detection tab ─────────────────────────────────────────────────────────
    if "Detection" in tab_map:
        with tab_map["Detection"]:
            det = metrics.detection_metrics
            f1 = 2 * det.precision * det.recall / (det.precision + det.recall + 1e-8)

            st.markdown("#### Faster R-CNN Detection Accuracy")
            kpi1, kpi2, kpi3, kpi4 = st.columns(4)
            with kpi1: st.metric("Precision", f"{det.precision * 100:.1f}%")
            with kpi2: st.metric("Recall", f"{det.recall * 100:.1f}%")
            with kpi3: st.metric("F1 Score", f"{f1 * 100:.1f}%")
            with kpi4: st.metric("Total Detections", det.num_detections)

            cnt1, cnt2, cnt3 = st.columns(3)
            with cnt1: st.metric("True Positives", det.num_true_positives)
            with cnt2: st.metric("False Positives", det.num_false_positives)
            with cnt3:
                tp_rate = det.num_true_positives / max(det.num_detections, 1)
                st.metric("TP Rate", f"{tp_rate * 100:.1f}%")

            st.markdown("---")
            dc1, dc2 = st.columns(2)

            with dc1:
                fig, ax = plt.subplots(figsize=(5, 4))
                names = ['Precision', 'Recall', 'F1']
                vals = [det.precision * 100, det.recall * 100, f1 * 100]
                bars = ax.bar(names, vals, color=['#3498db', '#e67e22', '#9b59b6'], width=0.5)
                ax.set_ylabel("Percentage (%)")
                ax.set_title("Detection Metrics")
                ax.set_ylim(0, 115)
                for bar, val in zip(bars, vals):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                            f'{val:.1f}%', ha='center', fontsize=11, fontweight='bold')
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            with dc2:
                fig, ax = plt.subplots(figsize=(5, 4))
                count_vals = [det.num_true_positives, det.num_false_positives]
                bars = ax.bar(['True Positives', 'False Positives'], count_vals,
                              color=['#27ae60', '#e74c3c'], width=0.5)
                ax.set_ylabel("Count")
                ax.set_title("Detection Counts")
                max_cv = max(count_vals) if max(count_vals) > 0 else 1
                for bar, val in zip(bars, count_vals):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max_cv * 0.02,
                            f'{val}', ha='center', fontsize=11, fontweight='bold')
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

    # ── Depth tab ─────────────────────────────────────────────────────────────
    if "Depth" in tab_map:
        with tab_map["Depth"]:
            d = metrics.depth_metrics
            st.markdown("#### Depth Estimation Accuracy")

            st.markdown("**Error Metrics** — lower is better")
            e1, e2, e3, e4 = st.columns(4)
            with e1: st.metric("MAE", f"{d.mae:.4f}")
            with e2: st.metric("RMSE", f"{d.rmse:.4f}")
            with e3: st.metric("Abs Rel", f"{d.abs_rel:.4f}")
            with e4: st.metric("Sq Rel", f"{d.sq_rel:.4f}")

            st.markdown("**Accuracy Thresholds** — higher is better")
            t1, t2, t3, t4 = st.columns(4)
            with t1: st.metric("δ < 1.25", f"{d.delta_1 * 100:.1f}%")
            with t2: st.metric("δ < 1.25²", f"{d.delta_2 * 100:.1f}%")
            with t3: st.metric("δ < 1.25³", f"{d.delta_3 * 100:.1f}%")
            with t4: st.metric("Samples Evaluated", d.num_samples)

            if metrics.num_valid_boxes > 0:
                st.markdown("**Per-Box Depth** (depth inside each detection box)")
                pb1, pb2, pb3 = st.columns(3)
                with pb1: st.metric("Per-Box MAE", f"{metrics.per_box_depth_mae:.4f}")
                with pb2: st.metric("Per-Box RMSE", f"{metrics.per_box_depth_rmse:.4f}")
                with pb3: st.metric("Valid Boxes", metrics.num_valid_boxes)

            st.markdown("---")
            dc1, dc2 = st.columns(2)

            with dc1:
                fig, ax = plt.subplots(figsize=(6, 4))
                error_names = ['MAE', 'RMSE', 'Abs Rel', 'Sq Rel']
                error_vals = [d.mae, d.rmse, d.abs_rel, d.sq_rel]
                bars = ax.bar(error_names, error_vals,
                              color=['#3498db', '#e74c3c', '#2ecc71', '#f39c12'])
                ax.set_ylabel("Error (lower is better)")
                ax.set_title("Depth Error Metrics")
                max_ev = max(error_vals) if max(error_vals) > 0 else 1
                for bar, val in zip(bars, error_vals):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max_ev * 0.02,
                            f'{val:.4f}', ha='center', fontsize=9)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            with dc2:
                fig, ax = plt.subplots(figsize=(6, 4))
                threshold_names = ['δ < 1.25', 'δ < 1.25²', 'δ < 1.25³']
                threshold_vals = [d.delta_1 * 100, d.delta_2 * 100, d.delta_3 * 100]
                bars = ax.bar(threshold_names, threshold_vals,
                              color=['#27ae60', '#2ecc71', '#a9dfbf'])
                ax.set_ylabel("Percentage (%)")
                ax.set_title("Accuracy Thresholds (higher is better)")
                ax.set_ylim(0, 110)
                for bar, val in zip(bars, threshold_vals):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                            f'{val:.1f}%', ha='center', fontsize=10, fontweight='bold')
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            # Scatter: pred vs GT
            if scatter_data:
                st.markdown("---")
                st.markdown("#### Predicted vs Ground Truth Depth (Per Object)")
                fig, ax = plt.subplots(figsize=(8, 6))
                class_names_unique = sorted(set(s[0] for s in scatter_data))
                cmap = plt.cm.get_cmap('tab10', max(len(class_names_unique), 1))
                class_to_color = {name: cmap(i) for i, name in enumerate(class_names_unique)}
                for cls_name in class_names_unique:
                    pts = [(p, g) for c, p, g in scatter_data if c == cls_name]
                    ax.scatter([g for p, g in pts], [p for p, g in pts],
                               c=[class_to_color[cls_name]], label=cls_name,
                               alpha=0.7, s=50, edgecolors='white', linewidths=0.5)
                all_vals = [g for _, _, g in scatter_data] + [p for _, p, _ in scatter_data]
                vmin, vmax = min(all_vals), max(all_vals)
                margin = (vmax - vmin) * 0.05
                lr = [max(0, vmin - margin), vmax + margin]
                ax.plot(lr, lr, 'k--', alpha=0.5, label='Perfect prediction')
                ax.set_xlabel("Ground Truth Depth (m)", fontsize=12)
                ax.set_ylabel("Predicted Depth (aligned, m)", fontsize=12)
                ax.set_title("Per-Object Depth: Predicted vs Ground Truth", fontsize=13, fontweight='bold')
                ax.legend(fontsize=9, loc='upper left')
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.set_aspect('equal', adjustable='datalim')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
                st.caption("Points on the dashed line = perfect prediction.")

            # Per-class MAE
            if metrics.per_class_depth_mae:
                st.markdown("---")
                st.markdown("#### Per-Class Depth MAE")
                pcls1, pcls2 = st.columns([1, 1.5])
                sorted_cls = sorted(metrics.per_class_depth_mae.items(), key=lambda x: x[1])
                with pcls1:
                    st.dataframe(pd.DataFrame([
                        {"Class": n, "MAE": f"{v:.4f}"} for n, v in sorted_cls
                    ]), use_container_width=True, hide_index=True)
                with pcls2:
                    if sorted_cls:
                        fig, ax = plt.subplots(figsize=(6, max(3, len(sorted_cls) * 0.45)))
                        names_cls = [n for n, _ in sorted_cls]
                        vals_cls = [v for _, v in sorted_cls]
                        colors_cls = plt.cm.magma(np.linspace(0.2, 0.8, len(names_cls)))
                        ax.barh(names_cls, vals_cls, color=colors_cls)
                        ax.set_xlabel("MAE (depth)")
                        ax.set_title("Depth Error by Class")
                        ax.spines['top'].set_visible(False)
                        ax.spines['right'].set_visible(False)
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()

    # ── Sample Gallery tab ────────────────────────────────────────────────────
    with tab_map["Sample Gallery"]:
        if not samples:
            st.info("No samples collected. Run tests to populate the gallery.")
        else:
            st.markdown(f"#### Sample Visualizations — {len(samples)} images")
            st.caption("RGB with detections  ·  Predicted depth  ·  Ground truth depth")
            for i, sample in enumerate(samples):
                img_label = os.path.basename(str(sample.get("image_path", f"sample_{i+1}")))
                with st.expander(f"Sample {i + 1}  —  {img_label}", expanded=(i == 0)):
                    g1, g2, g3 = st.columns(3)
                    with g1:
                        st.markdown("**RGB + Detections**")
                        if sample.get("annotated") is not None:
                            st.image(sample["annotated"], use_container_width=True)
                    with g2:
                        st.markdown("**Predicted Depth**")
                        if sample.get("depth_pred") is not None:
                            st.image(sample["depth_pred"], use_container_width=True)
                    with g3:
                        st.markdown("**Ground Truth Depth**")
                        if sample.get("depth_gt") is not None:
                            st.image(sample["depth_gt"], use_container_width=True)
                    if sample.get("detections"):
                        det_rows = [{
                            "Class": d.get("class_name", "?"),
                            "Score": f"{d.get('score', 0) * 100:.1f}%",
                            "Pred Depth (m)": f"{d.get('mean_depth_raw', 0):.3f}",
                        } for d in sample["detections"]]
                        st.dataframe(pd.DataFrame(det_rows), use_container_width=True, hide_index=True)

    # ── Comparison tab ────────────────────────────────────────────────────────
    if "Comparison" in tab_map:
        with tab_map["Comparison"]:
            _render_comparison_tab()

    # ── Save for comparison ───────────────────────────────────────────────────
    st.markdown("---")
    save_col, info_col = st.columns([1, 2])
    with save_col:
        if st.button("Save for Comparison", key="test_save_compare", use_container_width=True,
                     help="Save these results, then switch dataset & run again to compare"):
            compare_store = st.session_state.get("test_compare_results", {})
            compare_store[result_dataset] = {
                "metrics": metrics,
                "n": result_n,
                "threshold": result_threshold,
                "scope": scope,
            }
            st.session_state["test_compare_results"] = compare_store
            st.rerun()
    with info_col:
        saved = st.session_state.get("test_compare_results", {})
        if saved:
            st.caption(f"Saved: {', '.join(saved.keys())}. "
                       + ("Switch dataset & run to compare." if len(saved) < 2 else "Open Comparison tab above."))


def render_inference_page(pipeline, device_info):
    """Render the inference (single image) page."""
    render_page_intro(
        "Single-Image Inference",
        "Analyze one image with depth-aware object detection",
        "Use an uploaded image or a dataset sample to review detections and depth information in a single view.",
        stats=[
            ("Input modes", "Upload or browse"),
            ("Outputs", "Depth + objects"),
            ("Display", "Single image"),
        ],
    )

    input_mode = st.radio(
        "Input Source",
        options=["Upload Image", "Browse Dataset"],
        horizontal=True,
        label_visibility="collapsed",
        key="inference_input_mode",
    )

    img_np = None
    sensor_depth = None
    score_threshold = 0.5

    if input_mode == "Browse Dataset":
        dataset_col, number_col = st.columns([1.2, 0.8])
        with dataset_col:
            selected_dataset = st.selectbox(
                "Select Dataset",
                options=list(DATASETS.keys()),
                index=0,
                key="inference_dataset_new",
            )

        dataset, _ = load_dataset(selected_dataset)
        ds_config = DATASETS[selected_dataset]

        with number_col:
            sample_number = st.number_input(
                "Select Sample Number",
                min_value=1,
                max_value=len(dataset),
                value=1,
                step=1,
                key="inference_sample_number",
            )

        image_idx = int(sample_number) - 1
        img_tensor, target = dataset[image_idx]
        img_np = (img_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)

        if ds_config.get("depth_source") == "sensor_mm":
            loaded_depth = target["depth"].squeeze().numpy()
            if np.any(loaded_depth > 0):
                sensor_depth = loaded_depth

        st.caption(f"Image: {target['image_path']}")

    else:
        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png", "bmp"],
            label_visibility="collapsed",
            key="inference_uploader_new",
        )

        if uploaded_file is not None:
            image_bytes = uploaded_file.read()
            pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            img_np = np.array(pil_image)

    if img_np is None:
        st.markdown("---")
        render_empty_state(
            "Input Required",
            "Provide an image to begin inference",
            "Upload an RGB image or switch to dataset browsing to inspect a sample with detections, depth estimation, and per-object distance measurements.",
        )
        return

    with st.spinner("Processing..."):
        results = pipeline.process_image_simple(img_np, score_threshold=score_threshold)

    detections = results["detections"]
    depth_raw = results["depth_raw"]

    if sensor_depth is not None:
        depth_metric = sensor_depth
        using_sensor = True
    else:
        depth_metric = convert_to_metric_depth(depth_raw, "depth_anything")
        using_sensor = False

    H, W = depth_metric.shape
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["box"]]
        x1, x2 = np.clip([x1, x2], 0, W - 1)
        y1, y2 = np.clip([y1, y2], 0, H - 1)
        if x2 > x1 and y2 > y1:
            crop = depth_metric[y1:y2, x1:x2]
            if using_sensor:
                valid_depths = crop[crop > 0]
                det["depth_meters"] = float(np.median(valid_depths)) if valid_depths.size > 0 else 0.0
            else:
                det["depth_meters"] = float(crop.mean()) if crop.size > 0 else 0.0
        else:
            det["depth_meters"] = 0.0

    st.markdown("---")
    if using_sensor:
        img_col, pred_col, gt_col = st.columns(3)
        with img_col:
            st.markdown("#### Detections")
            st.image(draw_detections(img_np, detections) if detections else img_np, use_container_width=True)
        with pred_col:
            st.markdown("#### Predicted Depth")
            st.image(create_depth_colormap(depth_raw), use_container_width=True)
        with gt_col:
            st.markdown("#### Sensor Depth")
            depth_viz = depth_metric.copy()
            depth_viz[depth_viz <= 0] = np.nan
            st.image(create_depth_colormap(np.nan_to_num(depth_viz, nan=0)), use_container_width=True)
    else:
        img_col, depth_col = st.columns(2)
        with img_col:
            st.markdown("#### Detections")
            st.image(draw_detections(img_np, detections) if detections else img_np, use_container_width=True)
        with depth_col:
            st.markdown("#### Depth Map")
            st.image(create_depth_colormap(depth_raw), use_container_width=True)

    if detections and st.session_state.get("tts_enabled", True):
        tts_parts = [
            f"{det['class_name']} detected at {det.get('depth_meters', 0):.1f} meters."
            for det in detections
        ]
        tts_text = " ".join(tts_parts)
        import streamlit.components.v1 as components
        components.html(f"""
        <script>
        (function() {{
            if ('speechSynthesis' in window) {{
                window.speechSynthesis.cancel();
                var msg = new SpeechSynthesisUtterance("{tts_text}");
                msg.rate = 1.1; msg.volume = 1.0;
                window.speechSynthesis.speak(msg);
            }}
        }})();
        </script>
        """, height=0)

    st.markdown("---")
    det_tab, depth_tab = st.tabs(["Detections", "Depth"])

    with det_tab:
        if detections:
            detection_rows = [{
                "#": i + 1,
                "Object": det["class_name"],
                "Depth (m)": f"{det.get('depth_meters', 0):.2f}",
            } for i, det in enumerate(detections)]
            st.dataframe(pd.DataFrame(detection_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No objects were detected in the selected image.")

    with depth_tab:
        if using_sensor:
            valid_depths = depth_metric[depth_metric > 0]
            mean_depth = float(valid_depths.mean()) if valid_depths.size > 0 else 0.0
        else:
            mean_depth = float(depth_metric.mean())

        st.metric("Mean Depth", f"{mean_depth:.2f} m")

        if detections:
            depth_rows = [{
                "Object": det["class_name"],
                "Depth (m)": f"{det.get('depth_meters', 0):.2f}",
            } for det in detections]
            st.dataframe(pd.DataFrame(depth_rows), use_container_width=True, hide_index=True)
        else:
            st.info("Depth information is available only for detected objects.")

    return
    render_page_intro(
        "Single-Image Inference",
        "Analyze one image with depth-aware object detection",
        "Use an uploaded image or a dataset sample to review detections, depth range, and latency in a single view.",
        stats=[
            ("Runtime", device_info),
            ("Input modes", "Upload or browse"),
            ("Outputs", "Depth + objects"),
        ],
    )

    # Mode selection
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        input_mode = st.radio(
            "Input Source",
            options=["Upload Image", "Browse Dataset"],
            horizontal=True,
            label_visibility="collapsed"
        )
        st.caption(f"Running on {device_info}")

    img_np = None
    sensor_depth = None
    depth_source = "depth_anything"
    selected_dataset = None

    if input_mode == "Browse Dataset":
        # Dataset selection and image browser
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            selected_dataset = st.selectbox(
                "Select Dataset",
                options=list(DATASETS.keys()),
                index=0,  # Default to SUNRGB
                key="inference_dataset"
            )

        if selected_dataset:
            ds_config = DATASETS[selected_dataset]
            depth_source = ds_config.get("depth_source", "depth_anything")

            # Load dataset
            dataset, _ = load_dataset(selected_dataset)

            # Image selector
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                image_idx = st.slider(
                    "Select Image",
                    min_value=0,
                    max_value=len(dataset) - 1,
                    value=0,
                    key="image_selector"
                )

                # Load selected image
                img_tensor, target = dataset[image_idx]
                img_np = (img_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)

                # Reuse the depth map already loaded by the dataset so PNG/NPY
                # metadata variants behave consistently across the app.
                if ds_config.get("depth_source") == "sensor_mm":
                    loaded_depth = target["depth"].squeeze().numpy()
                    if np.any(loaded_depth > 0):
                        sensor_depth = loaded_depth

                st.caption(f"Image: {target['image_path']}")

    else:
        # Upload mode
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            uploaded_file = st.file_uploader(
                "Upload an image",
                type=["jpg", "jpeg", "png", "bmp"],
                label_visibility="collapsed"
            )

        if uploaded_file is not None:
            image_bytes = uploaded_file.read()
            pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            img_np = np.array(pil_image)

    if img_np is not None:
        # Threshold slider
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            score_threshold = st.slider(
                "Detection Confidence",
                min_value=0.1, max_value=0.9, value=0.5, step=0.1,
                label_visibility="visible"
            )

        # Process image
        with st.spinner("Processing..."):
            results = pipeline.process_image_simple(img_np, score_threshold=score_threshold)

        detections = results["detections"]
        depth_raw = results["depth_raw"]
        latency = results["latency"]

        # Use sensor depth if available, otherwise use Depth-Anything predictions
        if sensor_depth is not None:
            depth_metric = sensor_depth  # Already in meters
            depth_for_viz = sensor_depth
            using_sensor = True
        else:
            # Always use "depth_anything" conversion for model output.
            # depth_source describes the dataset's GT format, NOT the model output.
            # Depth-Anything outputs relative/inverse depth regardless of dataset.
            depth_metric = convert_to_metric_depth(depth_raw, "depth_anything")
            depth_for_viz = depth_raw
            using_sensor = False

        # Compute metric depth for each detection
        H, W = depth_metric.shape
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det["box"]]
            x1, x2 = np.clip([x1, x2], 0, W - 1)
            y1, y2 = np.clip([y1, y2], 0, H - 1)
            if x2 > x1 and y2 > y1:
                crop = depth_metric[y1:y2, x1:x2]
                if using_sensor:
                    # For sensor depth, use median of valid (non-zero) values
                    valid_depths = crop[crop > 0]
                    det["depth_meters"] = float(np.median(valid_depths)) if valid_depths.size > 0 else 0.0
                else:
                    det["depth_meters"] = float(crop.mean()) if crop.size > 0 else 0.0
            else:
                det["depth_meters"] = 0.0

        # Main visualization
        st.markdown("---")

        if using_sensor:
            # 3-panel comparison: RGB + Predicted Depth + Ground Truth Depth
            img_col, pred_col, gt_col = st.columns(3)

            with img_col:
                st.markdown("#### Detections")
                if detections:
                    display_img = draw_detections(img_np, detections)
                else:
                    display_img = img_np
                st.image(display_img, use_container_width=True)

            with pred_col:
                st.markdown("#### Predicted Depth (Depth-Anything)")
                pred_colored = create_depth_colormap(depth_raw)
                st.image(pred_colored, use_container_width=True)
                pred_metric = convert_to_metric_depth(depth_raw, "depth_anything")
                st.caption(f"Range: {pred_metric.min():.2f}m - {pred_metric.max():.2f}m")

            with gt_col:
                st.markdown("#### Sensor Depth (Ground Truth)")
                depth_viz = depth_metric.copy()
                depth_viz[depth_viz <= 0] = np.nan
                depth_colored = create_depth_colormap(np.nan_to_num(depth_viz, nan=0))
                valid_depths = depth_metric[depth_metric > 0]
                if valid_depths.size > 0:
                    range_text = f"Range: {valid_depths.min():.2f}m - {valid_depths.max():.2f}m"
                else:
                    range_text = "No valid depth data"
                st.image(depth_colored, use_container_width=True)
                st.caption(range_text)

            # Error heatmap between predicted and GT
            if valid_depths is not None and valid_depths.size > 0:
                with st.expander("Depth Error Heatmap (Predicted vs Ground Truth)", expanded=False):
                    valid_mask = depth_metric > 0
                    pred_metric_full = convert_to_metric_depth(depth_raw, "depth_anything")
                    error_map = np.zeros_like(depth_metric)
                    error_map[valid_mask] = np.abs(pred_metric_full[valid_mask] - depth_metric[valid_mask])

                    fig, ax = plt.subplots(figsize=(8, 5))
                    im = ax.imshow(error_map, cmap='hot')
                    ax.set_title("Absolute Depth Error (|predicted - ground truth|)", fontweight='bold')
                    ax.axis('off')
                    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    cbar.set_label("Error (meters)")
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()
        else:
            # 2-panel layout for uploaded images (no GT)
            img_col, depth_col = st.columns(2)

            with img_col:
                st.markdown("#### Detections")
                if detections:
                    display_img = draw_detections(img_np, detections)
                else:
                    display_img = img_np
                st.image(display_img, use_container_width=True)

            with depth_col:
                st.markdown("#### Depth Map (Depth-Anything)")
                depth_colored = create_depth_colormap(depth_raw)
                range_text = f"Depth range: {depth_metric.min():.2f}m - {depth_metric.max():.2f}m"
                st.image(depth_colored, use_container_width=True)
                st.caption(range_text)

        # --- TTS for inference page ---
        if detections and st.session_state.get("tts_enabled", True):
            tts_parts = []
            for det in detections:
                depth_m = det.get("depth_meters", 0)
                tts_parts.append(f"{det['class_name']} detected at {depth_m:.1f} meters.")
            tts_text = " ".join(tts_parts)
            import streamlit.components.v1 as components
            components.html(f"""
            <script>
            (function() {{
                if ('speechSynthesis' in window) {{
                    window.speechSynthesis.cancel();
                    var msg = new SpeechSynthesisUtterance("{tts_text}");
                    msg.rate = 1.1; msg.volume = 1.0;
                    window.speechSynthesis.speak(msg);
                }}
            }})();
            </script>
            """, height=0)

        # Tabs for different metrics
        st.markdown("---")

        tab1, tab2, tab3 = st.tabs(["Detections", "Depth", "Latency"])

        # Tab 1: Detections
        with tab1:
            if detections:
                st.markdown(f"**{len(detections)} objects detected**")

                # Summary table
                df_data = []
                for i, det in enumerate(detections):
                    df_data.append({
                        "#": i + 1,
                        "Object": det["class_name"],
                        "Confidence": f"{det['score']:.1%}",
                        "Depth (m)": f"{det.get('depth_meters', 0):.2f}",
                    })
                df = pd.DataFrame(df_data)
                st.dataframe(df, use_container_width=True, hide_index=True)
            else:
                st.info("No objects detected. Try lowering the confidence threshold.")

        # Tab 2: Depth Info
        with tab2:
            d_col1, d_col2, d_col3, d_col4 = st.columns(4)
            with d_col1:
                st.metric("Min", f"{depth_metric.min():.2f} m")
            with d_col2:
                st.metric("Max", f"{depth_metric.max():.2f} m")
            with d_col3:
                st.metric("Mean", f"{depth_metric.mean():.2f} m")
            with d_col4:
                st.metric("Std", f"{depth_metric.std():.2f} m")

            # Per-object depth if detections exist
            if detections:
                st.markdown("##### Object Depths (meters)")
                obj_names = [d["class_name"] for d in detections]
                obj_depths = [d.get("depth_meters", 0) for d in detections]

                fig, ax = plt.subplots(figsize=(10, max(3, len(detections) * 0.4)))
                colors = plt.cm.magma(np.linspace(0.2, 0.8, len(detections)))
                bars = ax.barh(obj_names, obj_depths, color=colors)
                ax.set_xlabel("Depth (meters)")
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                for bar, depth in zip(bars, obj_depths):
                    ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                            f'{depth:.2f}m', va='center', fontsize=9)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

        # Tab 3: Latency
        with tab3:
            l_col1, l_col2 = st.columns([1, 2])

            with l_col1:
                st.metric("Total", f"{latency.total_ms:.0f} ms")
                st.metric("Depth Model", f"{latency.depth_estimation_ms:.0f} ms")
                st.metric("Detector", f"{latency.detection_ms:.0f} ms")

            with l_col2:
                # Pie chart
                fig, ax = plt.subplots(figsize=(5, 5))
                sizes = [
                    latency.depth_estimation_ms,
                    latency.detection_ms,
                    latency.preprocessing_ms + latency.postprocessing_ms
                ]
                labels = ['Depth', 'Detection', 'Other']
                colors = ['#667eea', '#764ba2', '#ed64a6']

                wedges, texts, autotexts = ax.pie(
                    sizes, labels=labels, colors=colors, autopct='%1.0f%%',
                    startangle=90, pctdistance=0.75,
                    wedgeprops=dict(width=0.5, edgecolor='white')
                )
                for autotext in autotexts:
                    autotext.set_fontsize(10)
                    autotext.set_fontweight('bold')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            # FPS estimate
            fps = 1000 / latency.total_ms if latency.total_ms > 0 else 0
            st.markdown(f"**Throughput: {fps:.1f} FPS**")

    else:
        # Placeholder when no image uploaded
        st.markdown("---")
        render_empty_state(
            "Input Required",
            "Provide an image to begin inference",
            "Upload an RGB image or switch to dataset browsing to inspect a sample with detections, depth estimation, and per-object distance measurements.",
        )


def render_live_page(pipeline, device_info):
    """Real-time webcam inference with proximity-based safety alerts."""
    import cv2

    render_page_intro(
        "Live Capture and Safety Assessment",
        "Capture a frame and review proximity-aware safety alerts",
        "Acquire a camera image, review detections alongside the depth map, and inspect nearby hazards with optional voice feedback.",
        stats=[
            ("Capture", "Camera frame"),
            ("Alerts", "Proximity aware"),
            ("Output", "Annotated image"),
        ],
    )

    DANGEROUS_CLASSES = {
        "Knife": ("CRITICAL", "Sharp object"),
        "Scissors": ("CRITICAL", "Sharp object"),
        "Person": ("HIGH", "Person"),
        "Car": ("HIGH", "Vehicle"),
        "Truck": ("HIGH", "Large vehicle"),
        "Van": ("HIGH", "Vehicle"),
        "Motorcycle": ("HIGH", "Vehicle"),
        "Traffic cone": ("MEDIUM", "Road hazard"),
        "Barrel/bucket": ("MEDIUM", "Obstacle"),
        "Ladder": ("MEDIUM", "Fall hazard"),
        "Skateboard": ("MEDIUM", "Moving hazard"),
        "Traffic Light": ("LOW", "Road signal"),
        "Stop Sign": ("LOW", "Road signal"),
        "Fire Hydrant": ("LOW", "Obstacle"),
        "Boat": ("LOW", "Watercraft"),
        "Airplane": ("LOW", "Aircraft"),
        "Train": ("HIGH", "Heavy vehicle"),
    }

    ALERT_STYLES = {
        "CRITICAL": ("CRITICAL", "#FF4B4B", "Critical"),
        "HIGH": ("HIGH", "#FF8C00", "High"),
        "MEDIUM": ("CAUTION", "#FFC107", "Caution"),
        "LOW": ("NOTICE", "#17A2B8", "Notice"),
    }

    def proximity_label(mean_depth_norm):
        if mean_depth_norm > 0.72:
            return "VERY CLOSE", "#FF4B4B"
        if mean_depth_norm > 0.50:
            return "CLOSE", "#FF8C00"
        if mean_depth_norm > 0.30:
            return "MODERATE", "#FFC107"
        return "FAR", "#28A745"

    show_depth = st.checkbox("Show Depth Map", value=True, key="live_show_depth_new")
    st.info("Capture a frame below to run live analysis.")
    st.markdown("---")

    img_file = st.camera_input("Point camera at scene and capture", key="live_camera_new")
    if img_file is None:
        render_empty_state(
            "Camera Input Required",
            "Capture a frame to begin live analysis",
            "The pipeline will perform depth estimation, object detection, and safety assessment after a camera image is captured.",
        )
        return

    pil_img = Image.open(img_file).convert("RGB")
    img_np = np.array(pil_img)

    with st.spinner("Running pipeline..."):
        results = pipeline.process_image_simple(img_np, score_threshold=0.4)

    detections = results["detections"]
    depth_norm_map = results["depth_normalized"]

    annotated = img_np.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["box"]]
        cls = det["class_name"]
        prox_label, _ = proximity_label(det["mean_depth"])

        if cls in DANGEROUS_CLASSES:
            level = DANGEROUS_CLASSES[cls][0]
            box_color_map = {
                "CRITICAL": (220, 50, 50),
                "HIGH": (255, 140, 0),
                "MEDIUM": (255, 193, 7),
                "LOW": (23, 162, 184),
            }
            bgr = box_color_map.get(level, (100, 200, 100))
        else:
            bgr = (23, 162, 184)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), bgr, 2)
        label_txt = f"{cls} | {prox_label}"
        (tw, th), _ = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), bgr, -1)
        cv2.putText(annotated, label_txt, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    if show_depth:
        col_img, col_depth = st.columns(2)
        with col_img:
            st.image(annotated, caption="Detections", use_container_width=True)
        with col_depth:
            st.image(create_depth_colormap(depth_norm_map), caption="Depth Map", use_container_width=True)
    else:
        st.image(annotated, caption="Detections", use_container_width=True)

    st.markdown("---")
    st.markdown("#### Safety Alerts")

    danger_detections = [d for d in detections if d["class_name"] in DANGEROUS_CLASSES]
    safe_detections = [d for d in detections if d["class_name"] not in DANGEROUS_CLASSES]

    if not detections:
        st.success("No objects were detected in the captured frame.")
    elif not danger_detections:
        st.success(f"No dangerous objects were detected. {len(safe_detections)} additional object(s) were identified.")
    else:
        level_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
        danger_detections.sort(
            key=lambda d: (
                level_order.get(DANGEROUS_CLASSES[d["class_name"]][0], 4),
                -d["mean_depth"],
            )
        )

        for det in danger_detections:
            cls = det["class_name"]
            level, category = DANGEROUS_CLASSES[cls]
            icon, color, level_label = ALERT_STYLES[level]
            prox_label, _ = proximity_label(det["mean_depth"])

            st.markdown(
                f"""<div style="
                    background: {color}18;
                    border-left: 5px solid {color};
                    border-radius: 8px;
                    padding: 0.8rem 1rem;
                    margin: 0.4rem 0;
                    color: #101820;
                ">
                <strong style="color:#101820;">{icon} {level_label} - {cls}</strong>
                &nbsp;&nbsp;|&nbsp;&nbsp;
                <span style="color:{color}; font-weight:600;">{prox_label}</span>
                &nbsp;&nbsp;|&nbsp;&nbsp;
                {category}
                </div>""",
                unsafe_allow_html=True,
            )

        if safe_detections:
            st.caption(f"Additional objects detected: {', '.join(d['class_name'] for d in safe_detections)}")

    if detections and st.session_state.get("tts_enabled", True):
        tts_messages = []
        for det in detections:
            cls = det["class_name"]
            prox, _ = proximity_label(det["mean_depth"])
            if cls in DANGEROUS_CLASSES:
                level, category = DANGEROUS_CLASSES[cls]
                tts_messages.append(f"Warning. {cls} detected. {prox}. {category}.")
            else:
                tts_messages.append(f"{cls} detected. {prox}.")

        combined = " ".join(tts_messages)
        import streamlit.components.v1 as components
        components.html(f"""
        <script>
        (function() {{
            if ('speechSynthesis' in window) {{
                window.speechSynthesis.cancel();
                var msg = new SpeechSynthesisUtterance("{combined}");
                msg.rate = 1.1;
                msg.pitch = 1.0;
                msg.volume = 1.0;
                window.speechSynthesis.speak(msg);
            }}
        }})();
        </script>
        """, height=0)

    return

    # --- Dangerous class definitions: (alert_level, label) ---
    DANGEROUS_CLASSES = {
        "Knife":         ("CRITICAL", "Sharp object"),
        "Scissors":      ("CRITICAL", "Sharp object"),
        "Person":        ("HIGH",     "Person"),
        "Car":           ("HIGH",     "Vehicle"),
        "Truck":         ("HIGH",     "Large vehicle"),
        "Van":           ("HIGH",     "Vehicle"),
        "Motorcycle":    ("HIGH",     "Vehicle"),
        "Traffic cone":  ("MEDIUM",   "Road hazard"),
        "Barrel/bucket": ("MEDIUM",   "Obstacle"),
        "Ladder":        ("MEDIUM",   "Fall hazard"),
        "Skateboard":    ("MEDIUM",   "Moving hazard"),
        "Traffic Light": ("LOW",      "Road signal"),
        "Stop Sign":     ("LOW",      "Road signal"),
        "Fire Hydrant":  ("LOW",      "Obstacle"),
        "Boat":          ("LOW",      "Watercraft"),
        "Airplane":      ("LOW",      "Aircraft"),
        "Train":         ("HIGH",     "Heavy vehicle"),
    }

    ALERT_STYLES = {
        "CRITICAL": ("🔴", "#FF4B4B", "CRITICAL DANGER"),
        "HIGH":     ("🟠", "#FF8C00", "HIGH RISK"),
        "MEDIUM":   ("🟡", "#FFC107", "CAUTION"),
        "LOW":      ("🔵", "#17A2B8", "NOTICE"),
    }

    # Proximity labels from normalized depth (higher = closer in Depth-Anything)
    def proximity_label(mean_depth_norm):
        if mean_depth_norm > 0.72:
            return "VERY CLOSE", "#FF4B4B"
        elif mean_depth_norm > 0.50:
            return "CLOSE", "#FF8C00"
        elif mean_depth_norm > 0.30:
            return "MODERATE", "#FFC107"
        else:
            return "FAR", "#28A745"

    render_page_intro(
        "Live Capture and Safety Assessment",
        "Capture a frame and review proximity-aware safety alerts",
        "Acquire a camera image, review detections alongside the depth map, and inspect nearby hazards with optional voice feedback.",
        stats=[
            ("Runtime", device_info),
            ("Capture", "Camera frame"),
            ("Alerts", "Proximity aware"),
        ],
    )

    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([1, 1, 2])
    with col_ctrl1:
        threshold = st.slider("Detection Threshold", 0.1, 0.9, 0.4, 0.05, key="live_threshold")
    with col_ctrl2:
        show_depth = st.checkbox("Show Depth Map", value=True, key="live_show_depth")
    with col_ctrl3:
        st.info("Take a photo below. Hit the camera button to capture and analyze.")

    st.markdown("---")

    # Camera input
    img_file = st.camera_input("Point camera at scene and capture", key="live_camera")

    if img_file is not None:
        # Load image
        pil_img = Image.open(img_file).convert("RGB")
        img_np = np.array(pil_img)

        with st.spinner("Running pipeline..."):
            results = pipeline.process_image_simple(img_np, score_threshold=threshold)

        detections = results["detections"]
        depth_norm_map = results["depth_normalized"]
        latency = results["latency"]

        # --- Build annotated frame with colored boxes ---
        annotated = img_np.copy()
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = [int(v) for v in det["box"]]
            cls = det["class_name"]
            prox_label, prox_color = proximity_label(det["mean_depth"])

            # Box color: red for dangerous, blue otherwise
            if cls in DANGEROUS_CLASSES:
                level = DANGEROUS_CLASSES[cls][0]
                box_color_map = {
                    "CRITICAL": (220, 50, 50),
                    "HIGH": (255, 140, 0),
                    "MEDIUM": (255, 193, 7),
                    "LOW": (23, 162, 184),
                }
                bgr = box_color_map.get(level, (100, 200, 100))
            else:
                bgr = (100, 200, 100)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), bgr, 2)
            label_txt = f"{cls} | {prox_label} ({det['score']:.0%})"
            (tw, th), _ = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), bgr, -1)
            cv2.putText(annotated, label_txt, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # --- Layout: image | depth ---
        if show_depth:
            col_img, col_depth = st.columns(2)
            with col_img:
                st.image(annotated, caption="Detections", use_container_width=True)
            with col_depth:
                depth_colored = create_depth_colormap(depth_norm_map)
                st.image(depth_colored, caption="Depth Map (bright = close)", use_container_width=True)
        else:
            st.image(annotated, caption="Detections", use_container_width=True)

        # --- Safety Alert Panel ---
        st.markdown("---")
        st.markdown("#### Safety Alerts")

        danger_detections = [d for d in detections if d["class_name"] in DANGEROUS_CLASSES]
        safe_detections = [d for d in detections if d["class_name"] not in DANGEROUS_CLASSES]

        if not detections:
            st.success("No objects detected. Scene appears clear.")
        elif not danger_detections:
            st.success(f"No dangerous objects detected. {len(safe_detections)} safe object(s) in scene.")
        else:
            # Sort by proximity (closest first) then alert level
            level_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
            danger_detections.sort(
                key=lambda d: (
                    level_order.get(DANGEROUS_CLASSES[d["class_name"]][0], 4),
                    -d["mean_depth"]
                )
            )

            for det in danger_detections:
                cls = det["class_name"]
                level, category = DANGEROUS_CLASSES[cls]
                icon, color, level_label = ALERT_STYLES[level]
                prox_label, _ = proximity_label(det["mean_depth"])
                conf = det["score"]

                st.markdown(
                    f"""<div style="
                        background: {color}18;
                        border-left: 5px solid {color};
                        border-radius: 8px;
                        padding: 0.8rem 1rem;
                        margin: 0.4rem 0;
                    ">
                    <strong>{icon} {level_label} — {cls}</strong>
                    &nbsp;&nbsp;|&nbsp;&nbsp;
                    <span style="color:{color}; font-weight:600;">{prox_label}</span>
                    &nbsp;&nbsp;|&nbsp;&nbsp;
                    {category} &nbsp;&nbsp;|&nbsp;&nbsp; Confidence: {conf:.0%}
                    &nbsp;&nbsp;|&nbsp;&nbsp; Depth score: {det['mean_depth']:.2f}
                    </div>""",
                    unsafe_allow_html=True
                )

            if safe_detections:
                st.caption(f"{len(safe_detections)} additional non-dangerous object(s): "
                           + ", ".join(d["class_name"] for d in safe_detections))

        # --- TTS Voice Alerts ---
        tts_messages = []
        for det in detections:
            cls = det["class_name"]
            prox, _ = proximity_label(det["mean_depth"])
            if cls in DANGEROUS_CLASSES:
                level, category = DANGEROUS_CLASSES[cls]
                tts_messages.append(f"Warning! {cls} detected. {prox}. {category}.")
            else:
                tts_messages.append(f"{cls} detected. {prox}.")

        if tts_messages and st.session_state.get("tts_enabled", True):
            # Use browser Web Speech API for voice alerts
            combined = " ".join(tts_messages)
            import streamlit.components.v1 as components
            components.html(f"""
            <script>
            (function() {{
                if ('speechSynthesis' in window) {{
                    window.speechSynthesis.cancel();
                    var msg = new SpeechSynthesisUtterance("{combined}");
                    msg.rate = 1.1;
                    msg.pitch = 1.0;
                    msg.volume = 1.0;
                    window.speechSynthesis.speak(msg);
                }}
            }})();
            </script>
            """, height=0)

        # --- Latency strip ---
        st.markdown("---")
        l_col1, l_col2, l_col3, l_col4 = st.columns(4)
        l_col1.metric("Total", f"{latency.total_ms:.0f} ms")
        l_col2.metric("Depth Est.", f"{latency.depth_estimation_ms:.0f} ms")
        l_col3.metric("Detection", f"{latency.detection_ms:.0f} ms")
        l_col4.metric("FPS (est.)", f"{1000/latency.total_ms:.1f}" if latency.total_ms > 0 else "—")

    else:
        render_empty_state(
            "Camera Input Required",
            "Capture a frame to begin live analysis",
            "The pipeline will perform depth estimation, object detection, and safety assessment after a camera image is captured.",
        )


def render_about_page():
    """Render the About page with pipeline explanation, architecture, and scale discussion."""
    render_page_intro(
        "First-Time Guide",
        "How to use this application",
        "This page provides a short guide for first-time users and explains what each section of the application is designed to do.",
        stats=[
            ("Inference", "Single image"),
            ("Live", "Camera capture"),
            ("Testing", "Dataset evaluation"),
        ],
    )

    st.markdown("## Start Here")
    st.markdown("""
    1. Use **Inference** when you want to analyze one uploaded image or one dataset sample.
    2. Use **Live** when you want to capture a frame from the camera and review safety-related detections.
    3. Use **Testing** when you want to evaluate performance on multiple samples from a dataset.
    """)

    st.markdown("---")
    st.markdown("## What the System Produces")
    st.markdown("""
    The application combines **monocular depth estimation** and **object detection** to produce:

    - detected objects in the input image
    - a depth map for the scene
    - estimated distance values for detected objects
    - dataset-level evaluation charts in the Testing section
    """)

    st.markdown("---")
    guide_col1, guide_col2 = st.columns(2)
    with guide_col1:
        st.markdown("### Inference")
        st.markdown("""
        - Select **Upload Image** to analyze your own image.
        - Select **Browse Dataset** to inspect a numbered sample from the dataset.
        - Review the detection image, depth map, and the simplified result tables.
        """)

        st.markdown("### Live")
        st.markdown("""
        - Capture a frame using the camera input.
        - Review the annotated image and the depth map.
        - Read the safety alerts for nearby or potentially hazardous objects.
        """)

    with guide_col2:
        st.markdown("### Testing")
        st.markdown("""
        - Select the dataset and choose the number of samples to evaluate.
        - Run the evaluation to generate the detection and depth summary charts.
        - Use the sample gallery to inspect qualitative results.
        """)

        st.markdown("### Practical Notes")
        st.markdown("""
        - Higher-quality input images generally improve visual interpretability.
        - Camera-based depth estimation is approximate and should be interpreted as an aid, not an exact measurement.
        - Dataset-based evaluation is the most appropriate section for reporting quantitative results.
        """)

    st.markdown("---")
    st.markdown("## Recommended Workflow")
    st.markdown("""
    For a first demonstration, begin with **Inference**, then try **Live** for a camera-based example,
    and finally open **Testing** to review evaluation charts across a larger sample.
    """)

    return
    render_page_intro(
        "System Overview",
        "Understand the structure of the depth and detection pipeline",
        "This overview summarizes the model architecture, fusion logic, scale assumptions, and the methodological considerations behind the reported results.",
        stats=[
            ("Depth model", "Depth-Anything ViT-S"),
            ("Detector", "Faster R-CNN"),
            ("Focus", "Fusion + evaluation"),
        ],
    )

    st.markdown("## Pipeline Architecture")
    st.markdown("""
    This system implements a **joint monocular depth estimation and object detection pipeline**.
    A single RGB image is processed by two models in parallel, and their outputs are fused
    to produce **per-object depth measurements** in meters.
    """)

    st.markdown("### System Overview")
    st.code("""
    RGB Image (H x W x 3)
            |
            +--------+--------+
            |                 |
       Depth-Anything    Faster R-CNN
       (DINOv2 + DPT)   (ResNet50-FPN)
            |                 |
       Depth Map         Detections
       (H x W)          (boxes, labels, scores)
            |                 |
            +--------+--------+
                     |
              Fusion: Per-box depth
                     |
              Final Output
              (class + score + distance in meters)
    """, language=None)

    # Two columns for the two model architectures
    arch_col1, arch_col2 = st.columns(2)

    with arch_col1:
        st.markdown("### Depth Estimation: Depth-Anything")
        st.markdown("""
        **Architecture:** DINOv2 Vision Transformer + DPT Decoder

        | Component | Detail |
        |-----------|--------|
        | Backbone | DINOv2 ViT-S (24.8M params) |
        | Input size | 518 x 518 (37 x 37 patches) |
        | Patch size | 14 x 14 pixels |
        | Decoder | Dense Prediction Transformer (DPT) |
        | Output | Relative depth map (higher = closer) |
        | Inference | ~25ms on GPU |

        **Process:**
        1. Image resized to 518x518 (multiple of 14 for patch embedding)
        2. ImageNet normalization (mean/std)
        3. DINOv2 encoder extracts features at 4 intermediate layers
        4. DPT decoder fuses multi-scale features bottom-up
        5. Output: relative/inverse depth map
        """)

    with arch_col2:
        st.markdown("### Object Detection: Faster R-CNN")
        st.markdown("""
        **Architecture:** ResNet50-FPN + RPN + RoI Head

        | Component | Detail |
        |-----------|--------|
        | Backbone | ResNet-50 with FPN |
        | Parameters | ~41M |
        | Pre-trained | COCO, fine-tuned on custom data |
        | Classes | 7 objects + background |
        | Inference | ~35ms on GPU |

        **Process:**
        1. ResNet-50 extracts multi-scale features (C2-C5)
        2. FPN builds top-down feature pyramid (P2-P5)
        3. RPN generates ~1000 region proposals
        4. RoI Align extracts 7x7 features per proposal
        5. Classification + bounding box regression heads
        """)

    st.markdown("---")
    st.markdown("### Depth-Detection Fusion")
    st.markdown("""
    For each detected object, the depth map is cropped to the bounding box region:

    - **Sensor depth (ground truth):** Median of valid (non-zero) pixels in the box.
      Median is robust to sensor noise and invalid pixels (0 = no reading, 65535 = saturated).
    - **Model depth (Depth-Anything):** Mean of all pixels in the box.
      Model predictions are smooth and continuous with no invalid values.
    """)

    st.markdown("---")
    st.markdown("### The Scale Ambiguity Challenge")
    st.markdown("""
    Monocular depth estimation from a single image is fundamentally **ill-posed**: a small
    object close to the camera looks identical to a large object far away. Depth-Anything
    outputs **relative depth** (no absolute scale), so we need to convert it to meters.
    """)

    scale_col1, scale_col2 = st.columns(2)

    with scale_col1:
        st.markdown("#### Depth-Anything (Model Predictions)")
        st.code("""
Inverse relative depth
(higher values = closer)
        |
Normalize to [0, 1]
d = (raw - min) / (max - min)
        |
Invert + Scale:
metric = (1 - d) * scale + offset
        |
Approximate metric depth
(~0.05m to 1.5m range)
        """, language=None)
        st.warning("Linear scaling cannot accurately map the full 0.27m-5.44m range in our dataset.")

    with scale_col2:
        st.markdown("#### Depth Sensor (Ground Truth)")
        st.code("""
Raw sensor output (uint16)
Values in millimeters
        |
Filter invalid values:
  0 = no measurement
  65535 = saturation
        |
Convert: meters = mm / 1000.0
        |
Clamp: [0.0, 20.0] meters
        |
True metric depth (accurate)
        """, language=None)
        st.success("Sensor depth provides accurate ground truth in meters.")

    st.markdown("---")
    st.markdown("### Depth Alignment (Evaluation)")
    st.markdown("""
    When ground truth is available, we calibrate predicted depth using **least-squares linear regression**:

    ```
    aligned_depth = a * predicted_depth + b
    ```

    Where `a` (scale) and `b` (shift) are found by minimizing `||a * P + b - G||^2` over all
    valid pixels. This corrects for the scale ambiguity inherent in monocular depth.
    """)

    st.markdown("---")
    st.markdown("### Datasets")

    ds_tab1, ds_tab2 = st.tabs(["SUNRGB", "Custom Dataset"])

    with ds_tab1:
        st.markdown("""
        | Property | Value |
        |----------|-------|
        | Total images | 10,335 |
        | Total annotations | 80,220 |
        | Unique classes | 1,068 (indoor objects) |
        | Depth format | PNG (uint16, sensor depth) |
        | Scene type | Indoor rooms |
        | Depth source | Depth-Anything predictions |
        """)

    with ds_tab2:
        st.markdown("""
        | Property | Value |
        |----------|-------|
        | Total images | 320 |
        | Total annotations | 320 |
        | Object classes | 7 |
        | Depth format | NPY (uint16, millimeters) + PNG |
        | Scene type | Close-range objects |
        | Distance range | 0.27m - 5.44m |
        | Mean distance | 1.41m |
        | Median distance | 0.91m |
        | Depth source | Real sensor (ground truth) |
        """)

        st.markdown("**Object Classes:** hand_saw, traffic_cone, trash_can, knife, socket, wodden_stappler, hammer")

        # Distance range visualization
        fig, ax = plt.subplots(figsize=(10, 3))
        class_ranges = {
            'knife': (0.38, 0.38),
            'wodden_stappler': (0.48, 0.54),
            'socket': (0.59, 0.59),
            'hand_saw': (0.69, 0.78),
            'hammer': (0.75, 0.75),
            'traffic_cone': (1.54, 2.02),
            'trash_can': (2.70, 2.77),
        }
        y_pos = 0
        colors_range = plt.cm.tab10(np.linspace(0, 0.7, len(class_ranges)))
        for (cls, (lo, hi)), color in zip(class_ranges.items(), colors_range):
            if lo == hi:
                ax.plot(lo, y_pos, 'o', color=color, markersize=10)
            else:
                ax.barh(y_pos, hi - lo, left=lo, height=0.4, color=color, alpha=0.8)
            ax.text(hi + 0.1, y_pos, f'{cls} ({lo:.2f}-{hi:.2f}m)', va='center', fontsize=9)
            y_pos += 1
        ax.set_xlabel("Distance (meters)")
        ax.set_title("Object Distance Ranges in Custom Dataset", fontweight='bold')
        ax.set_yticks([])
        ax.set_xlim(0, 3.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    st.markdown("### Performance")

    perf_col1, perf_col2 = st.columns(2)
    with perf_col1:
        st.markdown("#### Latency Breakdown (ViT-S)")
        fig, ax = plt.subplots(figsize=(5, 5))
        sizes = [25, 35, 5]
        labels = ['Depth-Anything\n(~25ms)', 'Faster R-CNN\n(~35ms)', 'Pre/Post\n(~5ms)']
        colors_perf = ['#667eea', '#764ba2', '#ed64a6']
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels, colors=colors_perf, autopct='%1.0f%%',
            startangle=90, pctdistance=0.75,
            wedgeprops=dict(width=0.5, edgecolor='white')
        )
        for autotext in autotexts:
            autotext.set_fontsize(10)
            autotext.set_fontweight('bold')
        ax.set_title("Total: ~65ms (~15 FPS)", fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with perf_col2:
        st.markdown("#### Model Sizes")
        model_data = pd.DataFrame({
            "Model": ["Depth-Anything ViT-S", "Depth-Anything ViT-B", "Depth-Anything ViT-L",
                       "Faster R-CNN (MYSUN)", "Faster R-CNN (Custom)"],
            "Parameters": ["24.8M", "97.5M", "335.3M", "~41M", "~41M"],
            "Checkpoint": ["~97 MB", "~390 MB", "~1.3 GB", "179 MB", "159 MB"],
        })
        st.dataframe(model_data, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("### References")
    st.markdown("""
    1. Yang et al., *"Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data"*, **CVPR 2024**
    2. Yang et al., *"Depth Anything V2"*, **NeurIPS 2024**
    3. Ranftl et al., *"Vision Transformers for Dense Prediction"* (DPT), **ICCV 2021**
    4. Ren et al., *"Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks"*, **NeurIPS 2015**
    5. Oquab et al., *"DINOv2: Learning Robust Visual Features without Supervision"*, **TMLR 2024**
    """)


def main():
    """Main application function."""
    available_modes = ["Inference", "Live", "Testing", "About"]
    active_model = st.session_state.get("active_model_select", list(DATASETS.keys())[0])
    mode = st.session_state.get("app_mode_select", "Inference")
    if mode not in available_modes:
        mode = "Inference"
        st.session_state["app_mode_select"] = mode
    tts_enabled = bool(st.session_state.get("tts_enabled", True))

    # Load pipeline for the selected model (cached per dataset name)
    with st.spinner("Loading models..."):
        try:
            pipeline = load_pipeline_for_eval(active_model)
            device_info = "GPU" if pipeline.device.type == "cuda" else "CPU"
        except Exception as e:
            st.error(f"Failed to load models: {e}")
            st.stop()

    render_app_hero(active_model, device_info, mode, tts_enabled)

    ctrl_col1, ctrl_col2 = st.columns([1.4, 1.0])
    with ctrl_col1:
        st.markdown("##### Model Selection")
        active_model = st.selectbox(
            "Active Model",
            options=list(DATASETS.keys()),
            key="active_model_select",
            help="Which detector checkpoint to use for Inference and Live modes",
        )

    with ctrl_col2:
        st.markdown("##### Audio Settings")
        tts_enabled = st.checkbox(
            "Enable browser voice alerts",
            value=tts_enabled,
            key="tts_enabled",
        )
        st.caption("Available in the Inference and Live sections when browser speech synthesis is supported.")

    st.markdown("#### Sections")
    mode = st.radio(
        "Mode",
        options=available_modes,
        horizontal=True,
        label_visibility="collapsed",
        key="app_mode_select",
    )
    render_mode_brief(mode)

    if mode == "Inference":
        render_inference_page(pipeline, device_info)
    elif mode == "Live":
        render_live_page(pipeline, device_info)
    elif mode == "Testing":
        render_testing_page()
    else:
        render_about_page()

    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div class="footer-note">
            Depth-Anything and Faster R-CNN based analysis pipeline for SUNRGB and custom dataset evaluation
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
