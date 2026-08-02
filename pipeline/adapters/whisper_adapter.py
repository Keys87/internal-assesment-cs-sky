"""faster-whisper transcription call. Library glue — no design decisions.

Runs Whisper on a WAV file and flattens the segment/word tree into a flat
list of word-level timestamps. What's DONE with these words (segmentation,
boundary snapping) is component 1 and lives in pipeline/stages/s2_segment.py.
"""

from pathlib import Path

from faster_whisper import WhisperModel

from pipeline.config import WHISPER_COMPUTE_TYPE, WHISPER_DEVICE, WHISPER_MODEL_SIZE

_model: WhisperModel | None = None


def _get_model() -> WhisperModel:
    global _model
    if _model is None:
        _model = WhisperModel(
            WHISPER_MODEL_SIZE,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
        )
    return _model


def transcribe(audio_path: Path) -> list[dict]:
    """Return a flat list of {word, start, end, probability} dicts, in order."""
    model = _get_model()
    segments, _info = model.transcribe(
        str(audio_path),
        word_timestamps=True,
    )

    words = []
    for segment in segments:
        for word in segment.words:
            words.append({
                "word": word.word.strip(),
                "start": word.start,
                "end": word.end,
                "probability": word.probability,
            })
    return words
