"""Component 4: windowed, confidence-weighted subject-position smoothing.
Fabricated detections only. Frames are sampled at 6 per second (30 fps source,
every 5th frame), so the 5-frame smoothing window is about 0.83s.

The lag bound used below is derived from the window, not chosen: once a
subject has moved, a trailing window of N frames is made up entirely of the new
position after N frames, so the crop must have fully caught up by then."""

import math

from pipeline.config import REFRAME_SMOOTHING_WINDOW
from pipeline.stages import s6_reframe
from tests.helpers import make_frames

FRAME_W = 1920
CROP_W = 608
HALF_CROP = CROP_W // 2
MAX_X = FRAME_W - CROP_W
SAMPLES_PER_SECOND = 6


def crop_xs(per_frame):
    path = s6_reframe.run(make_frames(per_frame), FRAME_W, CROP_W)
    return [p.crop_x for p in path]


def target(centre):
    return round(centre - HALF_CROP)


def test_stationary_subject_has_zero_jitter():
    xs = crop_xs([[(960.0, 0.9)]] * (30 * SAMPLES_PER_SECOND))
    assert set(xs) == {target(960.0)}


def test_moving_subject_is_followed_without_overshoot_or_lag_beyond_window():
    before, after = target(500.0), target(1400.0)
    xs = crop_xs([[(500.0, 0.9)]] * 90 + [[(1400.0, 0.9)]] * 90)

    assert xs[89] == before
    assert all(a <= b for a, b in zip(xs, xs[1:])), "path must be monotone"
    assert max(xs) <= after, "path must never overshoot the new position"
    assert xs[90 + REFRAME_SMOOTHING_WINDOW - 1] == after, "fully caught up after one window"


def test_move_is_smoothed_by_linear_recency_weights_not_jumped():
    # Window of 5, recency weights 1/5..5/5 (sum 3 for the five frames). After k+1
    # new frames the new position's share is 1/3, 3/5, 4/5, 14/15, 1, so the
    # smoothed centre moves 500 -> 800, 1040, 1220, 1340, 1400.
    assert REFRAME_SMOOTHING_WINDOW == 5
    xs = crop_xs([[(500.0, 0.9)]] * 90 + [[(1400.0, 0.9)]] * 90)
    assert xs[90:95] == [target(c) for c in (800.0, 1040.0, 1220.0, 1340.0, 1400.0)]


def test_low_confidence_detection_pulls_the_crop_less_than_a_high_confidence_one():
    steady = [[(500.0, 0.9)]] * 4
    low = crop_xs(steady + [[(1400.0, 0.1)]])[-1]
    high = crop_xs(steady + [[(1400.0, 0.9)]])[-1]
    assert target(500.0) < low < high


def test_gap_shorter_than_window_keeps_position():
    xs = crop_xs([[(500.0, 0.9)]] * 10 + [[]] * 3 + [[(500.0, 0.9)]] * 10)
    assert set(xs) == {target(500.0)}


def test_gap_longer_than_window_holds_last_position_and_does_not_snap_to_centre():
    # The subject moves before the gap, so "hold the last computed position" is
    # distinguishable from "go back to the first position" and from "re-centre".
    gap = REFRAME_SMOOTHING_WINDOW + 5
    xs = crop_xs([[(500.0, 0.9)]] * 10 + [[(1400.0, 0.9)]] * 10 + [[]] * gap)
    assert set(xs[-gap:]) == {target(1400.0)}
    assert target(1400.0) != target(FRAME_W / 2)


def test_leading_gap_is_back_filled_with_first_known_position():
    xs = crop_xs([[]] * 3 + [[(500.0, 0.9)]] * 10)
    assert xs[:3] == [target(500.0)] * 3


def test_clip_with_no_detection_is_centred():
    xs = crop_xs([[]] * 10)
    assert set(xs) == {round(FRAME_W / 2 - HALF_CROP)}


def test_subject_at_frame_edges_is_clamped_inside_the_frame():
    assert set(crop_xs([[(100.0, 0.9)]] * 10)) == {0}
    assert set(crop_xs([[(1900.0, 0.9)]] * 10)) == {MAX_X}


def test_nan_confidence_and_non_finite_bbox_do_not_poison_the_path():
    frames = make_frames([[(500.0, 0.9)]] * 10)
    frames[4]["detections"] = [{"bbox": (1350.0, 0.0, 1450.0, 200.0), "confidence": math.nan}]
    frames[6]["detections"] = [{"bbox": (0.0, 0.0, math.inf, 200.0), "confidence": 0.99}]

    xs = [p.crop_x for p in s6_reframe.run(frames, FRAME_W, CROP_W)]

    assert set(xs) == {target(500.0)}


def test_two_speakers_crop_follows_the_more_confident_one():
    left, right = 300.0, 1500.0
    first_half = [[(left, 0.9), (right, 0.7)]] * 90
    second_half = [[(left, 0.7), (right, 0.9)]] * 90
    frames = make_frames(first_half + second_half)

    path = s6_reframe.run(frames, FRAME_W, CROP_W)
    xs = [p.crop_x for p in path]

    assert set(xs[:90]) == {max(0, target(left))}
    switch = 90 + REFRAME_SMOOTHING_WINDOW - 1
    assert xs[switch] == target(right)
    assert path[switch].timestamp - path[90].timestamp < 1.0


def test_path_timestamps_are_clip_relative():
    frames = make_frames([[(500.0, 0.9)]] * 5)
    for f in frames:
        f["timestamp"] += 100.0

    path = s6_reframe.run(frames, FRAME_W, CROP_W)

    assert path[0].timestamp == 0.0


def test_crop_wider_than_frame_raises():
    import pytest

    with pytest.raises(ValueError):
        s6_reframe.run(make_frames([[(500.0, 0.9)]]), 500, 600)


def test_empty_input_returns_empty_path():
    assert s6_reframe.run([], FRAME_W, CROP_W) == []
