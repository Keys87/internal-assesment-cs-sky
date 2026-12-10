"""Stage 5: TRACK vs. LETTERBOX decision rule. STUDENT-OWNED — IA component 5.

The DECISION RULE is separate from the RENDERING of each mode
(pipeline/adapters/ffmpeg_ops.py handles that). Pure function: no video I/O,
no file paths, no imports from pipeline/adapters/ — testable with fabricated
detection sequences alone.

Contract:
    Input:  per-frame detections, e.g.
            list[{"frame_index": int, "timestamp": float, "detections": [
                {"bbox": (x1,y1,x2,y2), "confidence": float}, ...
            ]}]
            (matches the shape pipeline/adapters/detector.py produces per frame)
    Output: ValidatedClipTypeDecision(clip_type="TRACK" | "LETTERBOX")

No thresholds, by design:
    An earlier sketch of this stage had two tunable constants — a per-detection
    confidence cutoff and a fraction-of-frames ratio cutoff. Both were dropped
    because neither could be justified without picking a number. What replaced
    them:

    - A detector's confidence output is ALREADY a normalised score in [0, 1]
      expressing "how much do I believe a subject is here". That is a fuzzy
      membership degree in everything but name, so it is used directly rather
      than being collapsed to a boolean by a cutoff. Nothing to justify,
      because nothing is chosen.
    - The clip-level decision compares two complementary fuzzy sets against
      each other (degree_high vs degree_low) instead of testing the aggregate
      against a literal cutoff. Their crossover is fixed at 0.5 by the fact
      that they are mirror images summing to 1 — it is forced by the
      construction, not selected, and never appears as a constant in the code.

    Considered and rejected: shifting the crossover below 0.5 to be kinder to
    partially-visible faces. That would have needed a cited source for the new
    value, and the only defensible anchors are the libraries' own defaults —
    Ultralytics YOLO's predict() confidence default of 0.25 and mediapipe
    FaceDetection's min_detection_confidence default of 0.5. Neither is the
    value that softening would have wanted, so the symmetric crossover stays.

Aggregation choices:
    - Per frame, the strongest detection wins (max confidence). A frame with
      one clear subject and three weak spurious boxes should read as "subject
      present", not be dragged down by the noise.
    - A frame with no detections contributes 0.0, so empty frames dilute the
      aggregate rather than being skipped — absence is evidence here.
    - Clip level is the plain mean of per-frame presence.

Known limitation, deliberate, for the write-up:
    This stage is memoryless. It has no notion of a subject persisting across
    frames, so a real subject that the detector only catches intermittently —
    motion blur, fast pan, brief occlusion — reads identically to a subject
    that genuinely is not there. Example: 10 sampled frames, one detection at
    0.9 on frame 5 and nothing on the other nine, aggregates to 0.09 and
    returns LETTERBOX even if a person was visible throughout.

    Not fixed here on purpose. Tolerating gaps is temporal reasoning, which
    belongs to IA component 4 (windowed, confidence-weighted subject-position
    averaging with last-known-position holding across brief occlusions, in
    pipeline/stages/s6_reframe.py). Borrowing that logic into this stage would
    duplicate it and blur the boundary between the two components. Note this
    is component 4 the IA component, NOT pipeline/stages/s4_select.py, which
    operates on segments and scores and has no access to frame-level data at
    all.
"""
import math

from pipeline.schemas import ValidatedClipTypeDecision


def run(frame_detections: list[dict]) -> ValidatedClipTypeDecision:
    # Defensive only. Segments reaching this stage are video_runtime-sized
    # (15/30/60s), so a sampled-frame list is not expected to come back empty.
    if not frame_detections:
        return ValidatedClipTypeDecision(clip_type="LETTERBOX")

    # pipeline/adapters/detector.py casts the model's raw output with a bare
    # float(...) and no validation. A corrupted/degenerate frame (bad decode,
    # dropped frame, zero-variance input) can make YOLO or MediaPipe emit NaN
    # instead of a real score, which flows straight through unchanged. Left
    # unhandled, one NaN poisons the whole clip's aggregate (sum() involving
    # NaN -> NaN), and `NaN > NaN` evaluates False, so the decision silently
    # falls to LETTERBOX with no error - even overriding a genuine strong
    # detection elsewhere in the same clip. Treated as 0.0 here, consistent
    # with an empty frame already contributing 0.0: a NaN detection is
    # functionally just as useless as no detection at all.
    frame_presence = [
        max(
            (0.0 if math.isnan(d["confidence"]) else d["confidence"]
             for d in frame["detections"]),
            default=0.0,
        )
        for frame in frame_detections
    ]
    aggregate = sum(frame_presence) / len(frame_presence)

    degree_low = 1 - aggregate
    degree_high = aggregate
    return ValidatedClipTypeDecision(clip_type="TRACK" if degree_high > degree_low else "LETTERBOX")
