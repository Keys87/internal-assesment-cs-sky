"""Stage 6: subject-position averaging. STUDENT-OWNED — IA component 4.

The closest thing to a "classic algorithm" in this project.

Contract:
    Input:  noisy per-frame detections, same shape s5_clip_type.py consumes:
            list[{"frame_index": int, "timestamp": float, "detections": [
                {"bbox": (x1,y1,x2,y2), "confidence": float}, ...
            ]}]
            plus frame_width and crop_w, needed to clamp the crop rectangle
            inside the source frame (see "Why the signature grew" below).
    Output: a smoothed crop-x path: list[ValidatedCropPoint]. Each point is
            clip-relative and pre-clamped to [0, frame_width - crop_w];
            pipeline/adapters/ffmpeg_ops.dynamic_crop() now takes this type
            directly rather than raw (timestamp, crop_x) tuples.

Why the signature grew:
    dynamic_crop() renders whatever x-path it is handed and does no bounds
    checking of its own, and crop_w/crop_h are passed to it separately from
    the path. So this stage is the only place that can keep crop_x inside
    [0, frame_width - crop_w]. Computing that needs both numbers, which the
    original signature had no way to see.

The smoothing rule:
    Every sampled frame gets one weight, the product of two independent
    factors, both linear:

        weight = recency_weight * confidence
        recency_weight = i / N     (i = 1 for the oldest frame in the window,
                                    N for the current one)

    and the smoothed subject position is the weighted mean over a trailing
    window of N = REFRAME_SMOOTHING_WINDOW frames:

        smoothed = sum(weight * center_x) / sum(weight)

    Both factors are linear for the same reason — proportional trust. A
    detection the model is twice as sure about counts twice; a frame twice as
    recent counts twice. Alternatives were considered and rejected:

    - Squared/exponential confidence weighting punishes weak detections
      harder, which is only justified with evidence that confidence cleanly
      separates real detections from noise here. No such evidence, so the
      simpler proportional rule stands.
    - EMA and Kalman filtering both smooth well, but neither is *windowed* —
      they are infinite-horizon recursive filters, and CLAUDE.md's required
      behaviour is specifically windowed averaging.
    - A plain box window (no recency taper) leaves a hard edge: a frame's
      influence vanishes the instant it leaves the window, however confident
      it was, which shows up as a visible jerk in the crop path. The linear
      taper means a frame's weight is already near zero by the time it
      leaves, so nothing snaps. Note this is a separate concern from
      confidence weighting — a confident detection at the far end of the
      window is still an old one.
    - Exponential taper needs a decay constant with no natural anchor, and a
      raised-cosine taper is smoother still but much harder to justify in
      one line. Neither earns its extra explanation over the linear ramp.

Occlusion handling — no second constant:
    A frame with no detections contributes confidence 0.0, so its weight is
    0.0 and it neither pulls the average anywhere nor reinforces a stale
    position. It simply does not vote. That means a gap shorter than the
    window still has real detections inside the window to average from, and
    the path drifts rather than jumping.

    Once a gap is longer than the window, every frame in it has weight 0.0
    and sum(weight) == 0 — there is no information in the lookback range at
    all. That is the moment the smoothed value holds at the last one that was
    computed from real detections, and it keeps holding indefinitely until a
    real detection reappears. No timeout, no snap to centre.

    The window length is therefore also the definition of "brief occlusion".
    It did not need a separate threshold, and deliberately does not have one.

    Rejected: feeding a sentinel position (e.g. 0, or frame centre) into the
    average for frames with no detection. A sentinel is not neutral — it drags
    the smoothed position toward one specific x, so a subject occluded near
    the right edge would slide left toward the sentinel instead of staying
    put. Zero *weight* holds position; a zero *value* does not.

Two cases the locked design did not cover, decided here and flagged:
    - A clip that opens with an occlusion has no earlier value to hold, so
      those leading frames are back-filled with the first smoothed value that
      does get computed. This is the same "hold at the nearest known value"
      idea pointed backwards, and introduces no new constant.
    - A clip with no usable detection anywhere has nothing to hold or
      back-fill from, so the crop is centred. This is the one case where
      holding is impossible rather than merely inconvenient. It should be
      unreachable in practice: s5_clip_type.py would have classified such a
      clip LETTERBOX and it would never be reframed at all.

Which detection is tracked:
    The highest-confidence detection in each frame. Multi-speaker handling —
    averaging two subjects moving along the same axis, zooming out when they
    diverge — is designed but dormant: it needs content type confirmed (see
    CLAUDE.md) and, for the zoom-out branch, dynamic_crop() extended to accept
    a time-varying crop width, which it currently cannot do.

NaN confidences are treated as 0.0, matching s5_clip_type.py. The detector
adapter casts raw model output with a bare float() and no validation, so a
NaN from a degenerate frame would otherwise poison sum() and make the whole
weighted mean NaN.
"""
import math

from pipeline.config import REFRAME_SMOOTHING_WINDOW
from pipeline.schemas import ValidatedCropPoint


def _frame_subject(frame: dict) -> tuple[float, float]:
    """(centre_x, confidence) of the tracked detection in one frame.

    Confidence 0.0 means nothing worth tracking — either no detections at all,
    or none with usable confidence. The centre_x that comes back with it is
    never used, because a zero weight removes the term from the mean entirely.
    """
    best_centre = 0.0
    best_confidence = 0.0
    for detection in frame["detections"]:
        confidence = detection["confidence"]
        if math.isnan(confidence):
            confidence = 0.0
        x1, _, x2, _ = detection["bbox"]
        # detector.py casts bbox coordinates with a bare float()/.tolist(),
        # same lack of validation as confidence - a non-finite coordinate
        # must not compete for "best" (it would poison the smoothed mean
        # downstream with a NaN/inf centre), so treat it like a 0.0-confidence
        # detection instead of letting it through unguarded.
        if math.isnan(x1) or math.isnan(x2) or math.isinf(x1) or math.isinf(x2):
            confidence = 0.0
        if confidence > best_confidence:
            best_centre = (x1 + x2) / 2
            best_confidence = confidence
    return best_centre, best_confidence


def run(frame_detections: list[dict], frame_width: int, crop_w: int) -> list[ValidatedCropPoint]:
    if crop_w > frame_width:
        raise ValueError(
            f"crop_w ({crop_w}) is wider than the source frame ({frame_width}) - "
            "there is no valid crop_x for this request"
        )
    if not frame_detections:
        return []

    window = REFRAME_SMOOTHING_WINDOW
    subjects = [_frame_subject(frame) for frame in frame_detections]

    smoothed_centres: list[float | None] = []
    last_valid: float | None = None

    for current in range(len(frame_detections)):
        weighted_sum = 0.0
        weight_total = 0.0
        for index in range(max(0, current - window + 1), current + 1):
            centre, confidence = subjects[index]
            recency_weight = (index - current + window) / window
            weight = recency_weight * confidence
            weighted_sum += weight * centre
            weight_total += weight

        if weight_total > 0:
            last_valid = weighted_sum / weight_total
            smoothed_centres.append(last_valid)
        else:
            # Window holds no real detection. Hold the last value computed from
            # one; None here means none exists yet and this is a leading gap.
            smoothed_centres.append(last_valid)

    leading_fill = next((c for c in smoothed_centres if c is not None), None)
    if leading_fill is None:
        # A subject centre, not a crop_x - the crop_w/2 offset is applied below
        # like it is for every other value.
        leading_fill = frame_width / 2

    max_crop_x = frame_width - crop_w
    # frame["timestamp"] is source-video-absolute (frame_sampler computes it
    # against the source), but dynamic_crop() evaluates its expression against
    # the already-cut clip, whose t starts at 0. Rebasing to the first sampled
    # frame's timestamp makes the emitted path clip-relative to match.
    clip_start = frame_detections[0]["timestamp"]
    path = []
    for frame, centre in zip(frame_detections, smoothed_centres):
        if centre is None:
            centre = leading_fill
        crop_x = int(round(centre - crop_w / 2))
        crop_x = max(0, min(crop_x, max_crop_x))
        path.append(ValidatedCropPoint(timestamp=frame["timestamp"] - clip_start, crop_x=crop_x))
    return path
