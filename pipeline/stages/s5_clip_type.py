"""Stage 5: TRACK vs. LETTERBOX decision rule. STUDENT-OWNED — IA component 5.

The DECISION RULE (confidence threshold, detection ratio) is separate from
the RENDERING of each mode (pipeline/adapters/ffmpeg_ops.py handles that).
Keep this a pure function: no video I/O, no file paths, no imports from
pipeline/adapters/ — testable with fabricated detection sequences alone.

Contract:
    Input:  per-frame detections, e.g.
            list[{"frame_index": int, "timestamp": float, "detections": [
                {"bbox": (x1,y1,x2,y2), "confidence": float}, ...
            ]}]
            (matches the shape pipeline/adapters/detector.py produces per frame)
    Output: "TRACK" or "LETTERBOX"

Design questions to resolve and document in the IA write-up:
    - confidence threshold: what per-detection confidence counts as "found"?
      (see pipeline.config.CLIP_TYPE_CONFIDENCE_THRESHOLD — currently unset)
    - detection ratio threshold: what fraction of sampled frames must have a
      qualifying detection before choosing TRACK over LETTERBOX?
      (see pipeline.config.CLIP_TYPE_DETECTION_RATIO_THRESHOLD — currently unset)
    - edge cases: zero frames sampled, all frames below threshold, single
      detection surrounded by gaps
"""


def run(frame_detections: list[dict]) -> str:
    raise NotImplementedError(
        "TRACK vs. LETTERBOX decision rule is IA component 5 - student-owned. "
        "See module docstring for the contract. Must remain a pure function."
    )
