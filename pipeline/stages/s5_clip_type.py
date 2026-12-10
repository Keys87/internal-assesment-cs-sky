import math

from pipeline.schemas import ValidatedClipTypeDecision


def run(frame_detections: list[dict]) -> ValidatedClipTypeDecision:
    if not frame_detections:
        return ValidatedClipTypeDecision(clip_type="LETTERBOX")

    frame_presence = []
    for frame in frame_detections:
        frame_presence.append(max((0.0 if math.isnan(d["confidence"]) else d["confidence"] for d in frame["detections"]), default=0.0))

    aggregate_confidence = sum(frame_presence) / len(frame_presence)

    degree_low = 1 - aggregate_confidence
    degree_high = aggregate_confidence
    return ValidatedClipTypeDecision(clip_type="TRACK" if degree_high > degree_low else "LETTERBOX")
