"""Stage 6: subject-position averaging. STUDENT-OWNED — IA component 4.

The closest thing to a "classic algorithm" in this project. Claude Code has
NOT invented the smoothing strategy — this is a contract to satisfy, not an
algorithm to copy.

Contract:
    Input:  noisy per-frame detections, same shape s5_clip_type.py consumes:
            list[{"frame_index": int, "timestamp": float, "detections": [
                {"bbox": (x1,y1,x2,y2), "confidence": float}, ...
            ]}]
    Output: a smoothed crop-x path: list[(timestamp: float, crop_x: int)],
            the shape pipeline/adapters/ffmpeg_ops.dynamic_crop() consumes.

Required behaviours (per CLAUDE.md — how you satisfy them is yours to design):
    1. windowed averaging — smooth over a window of frames, not just the
       current frame's detection (see pipeline.config.REFRAME_SMOOTHING_WINDOW
       — currently unset)
    2. confidence weighting — lower-confidence detections should influence
       the smoothed position less than high-confidence ones
    3. last-known-position holding across brief occlusions — when a frame
       has no qualifying detection, hold rather than snapping to a default
       (e.g. center) or dropping the frame entirely

Design questions:
    - window size and shape (simple moving average? exponential decay?)
    - how "brief" an occlusion has to be before falling back to a default
      position instead of holding
    - which detection to track when multiple people are in frame (relevant
      once multi-speaker content is confirmed — see CLAUDE.md "Content type")
"""


def run(frame_detections: list[dict]) -> list[tuple]:
    raise NotImplementedError(
        "Subject-position averaging is IA component 4 - student-owned. "
        "See module docstring for the required behaviours and design questions."
    )
