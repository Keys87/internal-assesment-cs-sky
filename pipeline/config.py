"""Paths, environment, and tunables shared across the pipeline.

Library-glue only. Thresholds that belong to a protected component (see
CLAUDE.md) are declared here as named constants with no default committed,
so the decision stays visible instead of buried inside a stage.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / "env" / ".env"

load_dotenv(ENV_PATH)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

DATA_DIR = PROJECT_ROOT / "data"
INPUT_DIR = DATA_DIR / "input"
INTERMEDIATE_DIR = DATA_DIR / "intermediate"
OUTPUT_DIR = DATA_DIR / "output"

for d in (INPUT_DIR, INTERMEDIATE_DIR, OUTPUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- Whisper (component: none — library glue) ---
# CPU-only torch install (no CUDA) in env/ — int8 keeps CPU inference tractable.
WHISPER_MODEL_SIZE = "small"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"

# --- Groq (component 2 owns retry/state handling around this, not the call itself) ---
GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_TEMPERATURE = 0  # near-zero for score consistency — do not raise casually, see CLAUDE.md

# --- YOLO / detection (library glue) ---
YOLO_WEIGHTS = "yolo11n.pt"  # nano — CPU inference
FRAME_SAMPLE_INTERVAL = 5  # sample every Nth frame; revisit after CPU throughput smoke test

# --- Output video ---
OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920

# --- Punishment Constant ---
K = 1

# --- Component 5 (TRACK vs. LETTERBOX decision rule) ---
# TODO(student): set these. No default committed — see pipeline/stages/s5_clip_type.py.
CLIP_TYPE_CONFIDENCE_THRESHOLD = None
CLIP_TYPE_DETECTION_RATIO_THRESHOLD = None

# --- Component 4 (subject-position averaging) ---
# TODO(student): set this. No default committed — see pipeline/stages/s6_reframe.py.
REFRAME_SMOOTHING_WINDOW = None
