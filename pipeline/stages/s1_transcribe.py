"""Stage 1: transcribe audio to word-level timestamps. Library glue — thin orchestration.

Caches the word list to JSON in data/intermediate/ so Whisper is never
re-run once a transcript exists for a given audio file.
"""

import json
from pathlib import Path

from pipeline.adapters import whisper_adapter
from pipeline.config import INTERMEDIATE_DIR


def run(audio_path: Path) -> list[dict]:
    """Return a flat list of {word, start, end, probability} dicts."""
    cache_path = INTERMEDIATE_DIR / f"{Path(audio_path).stem}.words.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    words = whisper_adapter.transcribe(audio_path)
    cache_path.write_text(json.dumps(words, indent=2), encoding="utf-8")
    return words
