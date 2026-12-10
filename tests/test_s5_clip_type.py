"""Component 5: TRACK vs LETTERBOX decision rule. Pure function, fabricated
detection sequences only. The rule is the average of each frame's best
confidence (0 for an empty frame); TRACK only if that average is above 0.5."""

import math

import pytest

from pipeline.stages import s5_clip_type
from tests.helpers import make_frames


def decide(per_frame):
    return s5_clip_type.run(make_frames(per_frame)).clip_type


def frames_with(confident: int, conf: float, empty: int):
    return [[(500.0, conf)]] * confident + [[]] * empty


def test_eight_of_ten_frames_at_0_9_selects_track():
    assert decide(frames_with(8, 0.9, 2)) == "TRACK"


def test_three_of_ten_frames_at_0_9_selects_letterbox():
    assert decide(frames_with(3, 0.9, 7)) == "LETTERBOX"


def test_average_of_exactly_half_selects_letterbox():
    assert decide(frames_with(5, 1.0, 5)) == "LETTERBOX"


def test_no_subject_at_all_selects_letterbox():
    assert decide([[]] * 10) == "LETTERBOX"


def test_no_fixed_confidence_cutoff_only_the_average_matters():
    # 8 frames at 0.6 average 0.48; 8 frames at 0.7 average 0.56.
    assert decide(frames_with(8, 0.6, 2)) == "LETTERBOX"
    assert decide(frames_with(8, 0.7, 2)) == "TRACK"


def test_strongest_detection_in_a_frame_wins():
    noisy = [[(500.0, 0.9), (100.0, 0.1), (900.0, 0.1)]] * 10
    assert decide(noisy) == "TRACK"


def test_nan_confidence_counts_as_zero():
    frames = frames_with(8, 0.9, 0) + [[(500.0, math.nan)]] * 2
    assert decide(frames) == "TRACK"
    assert decide([[(500.0, math.nan)]] * 10) == "LETTERBOX"


def test_empty_frame_list_selects_letterbox():
    assert s5_clip_type.run([]).clip_type == "LETTERBOX"


def test_documented_limitation_single_detection_in_ten_frames():
    assert decide(frames_with(1, 0.9, 9)) == "LETTERBOX"
