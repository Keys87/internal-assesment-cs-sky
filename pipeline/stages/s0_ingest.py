"""Stage 0: acquire source video + extract audio. Library glue — thin orchestration."""

from pathlib import Path

from pipeline.adapters import ingest
from pipeline.config import INTERMEDIATE_DIR


def run(source: str) -> dict:
    """Acquire the video (download if URL) and extract 16kHz mono audio.

    Returns {"video_path": Path, "audio_path": Path, "metadata": dict}.
    """
    video_path = ingest.acquire(source, INTERMEDIATE_DIR)
    metadata = ingest.probe(video_path)
    audio_path = ingest.extract_audio(video_path, INTERMEDIATE_DIR / f"{video_path.stem}.wav")

    return {
        "video_path": video_path,
        "audio_path": audio_path,
        "metadata": metadata,
    }
