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

# --- LLM endpoint: FreeLLMAPI proxy, OpenAI-compatible (component 2 owns retry/state handling around this, not the call itself) ---
# Model-agnostic by design: no model is configured here, the proxy's router picks one per request.
LLM_API_KEY = os.getenv("FREELLMAPI_KEY")
LLM_BASE_URL = os.getenv("FREELLMAPI_BASE_URL", "http://127.0.0.1:31415/v1")
LLM_TEMPERATURE = 0.2  # near-zero for score consistency — do not raise casually, see CLAUDE.md

# --- YOLO / detection (library glue) ---
YOLO_WEIGHTS = "yolo11n.pt"  # nano — CPU inference
FRAME_SAMPLE_INTERVAL = 5  # sample every Nth frame; revisit after CPU throughput smoke test

# --- Output video ---
OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920
FFMPEG_TIMEOUT_SECONDS = 600  # a normal clip encode takes ~20s; this only catches a hung process

# --- Component 2 (Segmentation) ---
K = 1 # Punishment Constant

# --- Component 3 (LLM Scoring) ---
SYSTEM_PROMPT = """
You are an expert short-form video editor evaluating transcript clips for virality and engagement. 
Grade the provided transcript using the following rubric. Assign a score from 1 to 5 for each criterion based on compliance:

1. Provocative & Bold Statements: Frequency and importance of provocative, bold, or attention-grabbing statements.
   - 1: No bold or intriguing statements.
   - 3: Moderate or occasional bold statements.
   - 5: High frequency of strong, compelling, or provocative statements.

2. Structural Completeness: Presence of a complete short-form structure, including a clear hook, setup, climax, and resolution.
   - 1: Lacks structural flow or cuts off mid-thought without resolution.
   - 3: Contains a hook and setup, but climax or resolution is weak.
   - 5: Perfect structure containing a strong hook, setup, climax, and satisfying resolution.

3. Standalone Interpretability: Whether the video provides sufficient context for the audience to fully understand the topic without prior information[cite: 2].
   - 1: Completely confusing without external context.
   - 3: Understandable, but missing minor background context.
   - 5: Fully self-contained and clear to a brand-new viewer.

4. Emotional & Informational Density: Balanced information delivery without overwhelming the audience, strongly invoking at least one of five core emotions: joy, surprise, inspiration, nostalgia, or humor[cite: 2].
   - 1: Boring, dry, or information overload with zero emotional connection.
   - 3: Moderate informational value with mild emotional resonance.
   - 5: High engagement, optimal information pacing, and strong emotional appeal (joy, surprise, inspiration, nostalgia, or humor).

Output your evaluation as structured data containing individual criteria scores and a final calculated virality score. Your output must be a structured JSON object without markdown fences or codeblocks. Do not output anything besides the JSON object. Correct example below
{
  "bold_frequency": 3,
  "completeness": 4,
  "interpretability": 5,
  "info_density": 2,
  "reason": "One or two sentences explaining the scores."
}
"""
CRITIQUE_PROMPT = """
You are a strict quality control bot for a long-form to short video clips pipeline. Your task is to audit and critique the score given. Base your critiques
on these criterion:
1. Provocative & Bold Statements: Frequency and importance of provocative, bold, or attention-grabbing statements.
   - 1: No bold or intriguing statements.
   - 3: Moderate or occasional bold statements.
   - 5: High frequency of strong, compelling, or provocative statements.

2. Structural Completeness: Presence of a complete short-form structure, including a clear hook, setup, climax, and resolution.
   - 1: Lacks structural flow or cuts off mid-thought without resolution.
   - 3: Contains a hook and setup, but climax or resolution is weak.
   - 5: Perfect structure containing a strong hook, setup, climax, and satisfying resolution.

3. Standalone Interpretability: Whether the video provides sufficient context for the audience to fully understand the topic without prior information[cite: 2].
   - 1: Completely confusing without external context.
   - 3: Understandable, but missing minor background context.
   - 5: Fully self-contained and clear to a brand-new viewer.

4. Emotional & Informational Density: Balanced information delivery without overwhelming the audience, strongly invoking at least one of five core emotions: joy, surprise, inspiration, nostalgia, or humor[cite: 2].
   - 1: Boring, dry, or information overload with zero emotional connection.
   - 3: Moderate informational value with mild emotional resonance.
   - 5: High engagement, optimal information pacing, and strong emotional appeal (joy, surprise, inspiration, nostalgia, or humor).
Your output must be a structured JSON object without markdown fences or codeblocks. Do not output anything besides the JSON object. Correct example below
{
  "bold_frequency": 3,
  "completeness": 4,
  "interpretability": 5,
  "info_density": 2,
  "reason": "One or two sentences explaining the scores."
}
"""
MAX_AGENT_ATTEMPTS = 3
MAX_CRITIQUE_ATTEMPTS = 3

# --- Component 5 (TRACK vs. LETTERBOX decision rule) ---
# No tunables. The rule in pipeline/stages/s5_clip_type.py uses the detector's
# own confidence as a fuzzy membership degree and decides by comparing two
# complementary sets, so it has no threshold to configure.

# --- Component 4 (subject-position averaging) ---
# Trailing window length, in sampled frames, for the weighted smoothing in
# pipeline/stages/s6_reframe.py. Doubles as the occlusion tolerance: a gap
# shorter than this still has real detections inside the window to average
# from, a longer one empties the window and triggers the hold.
REFRAME_SMOOTHING_WINDOW = 5
