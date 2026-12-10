"""Builders for the offline test suite: fabricated words, scored segments,
per-frame detections, and a scripted fake LLM. Nothing here touches the
network, a real video, or a model."""

import json

from langchain_core.messages import AIMessage

from pipeline.schemas import ValidatedScoredSegment

SOURCE_FPS = 30
FRAME_SAMPLE_INTERVAL = 5  # matches pipeline.config.FRAME_SAMPLE_INTERVAL


def make_words(spec: list[tuple[str, float, float]]) -> list[dict]:
    """spec: (text, start, end). Mirrors s1_transcribe's word dicts."""
    return [
        {"word": text, "start": start, "end": end, "probability": 0.9}
        for text, start, end in spec
    ]


def make_scored(start: float, end: float, final_score: float, refined: bool = True, id: int = 0) -> ValidatedScoredSegment:
    return ValidatedScoredSegment(
        start=start, end=end, duration=end - start, id=id, start_word=0, end_word=0,
        score=0.0, bold_frequency=3, completeness=3, interpretability=3, info_density=3,
        reason="fabricated", rubric_total=12, final_score=final_score, refined=refined,
    )


def make_frames(per_frame: list[list[tuple[float, float]]], fps: int = SOURCE_FPS, interval: int = FRAME_SAMPLE_INTERVAL) -> list[dict]:
    """per_frame[i] is a list of (centre_x, confidence) detections for the i-th
    SAMPLED frame. Timestamps follow frame_sampler.py: every `interval`-th
    source frame, so a 30 fps source sampled every 5th frame gives 6 per second."""
    frames = []
    for i, detections in enumerate(per_frame):
        frame_index = i * interval
        frames.append({
            "frame_index": frame_index,
            "timestamp": frame_index / fps,
            "detections": [
                {"bbox": (cx - 50.0, 0.0, cx + 50.0, 200.0), "confidence": conf}
                for cx, conf in detections
            ],
        })
    return frames


def valid_scores(**overrides) -> str:
    base = {"bold_frequency": 3, "completeness": 3, "interpretability": 3, "info_density": 3, "reason": "ok"}
    base.update(overrides)
    return json.dumps(base)


class FakeModel:
    """Returns scripted replies in order; records every message list it was sent."""

    def __init__(self, replies: list):
        self.replies = list(replies)
        self.calls: list[list] = []

    def invoke(self, messages):
        self.calls.append(list(messages))
        return AIMessage(content=self.replies.pop(0))
