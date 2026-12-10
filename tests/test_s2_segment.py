"""Component 1: segmentation. Fabricated one-word-per-second transcripts, no
video. Tests check which segments survive; snap positions and penalty amounts
are deliberately not asserted."""

from pipeline.stages import s2_segment
from tests.helpers import make_words


def transcript(seconds: int, sentence_ends: set[int]):
    """One word per second; word i spans [i, i+1]. Words at the given indices
    end with a period."""
    return make_words([
        (f"w{i}." if i in sentence_ends else f"w{i}", float(i), float(i + 1))
        for i in range(seconds)
    ])


def surviving_ids(words, video_runtime, duration):
    segments = s2_segment.run(words, video_runtime, None, {"duration": duration})
    return [s.id for s in segments]


def test_segment_with_no_punctuation_in_its_window_is_eliminated():
    words = transcript(40, sentence_ends=set())
    assert surviving_ids(words, 25, 24) == []


def test_segment_with_punctuation_in_its_window_survives():
    words = transcript(40, sentence_ends={22})
    assert surviving_ids(words, 25, 24) == [0]


def test_previous_sentence_ending_15s_before_start_eliminates_segment():
    # Segment 1 starts at 25; the last period ends at 10.0 -> backward drift of exactly 15.0.
    words = transcript(50, sentence_ends={9, 48})
    assert 1 not in surviving_ids(words, 25, 30)


def test_previous_sentence_ending_just_under_15s_before_start_keeps_segment():
    # Last period before 25 ends at 11.0 -> drift of 14.0.
    words = transcript(50, sentence_ends={10, 48})
    assert 1 in surviving_ids(words, 25, 30)


def test_eliminating_segments_1_and_3_leaves_the_others_intact():
    # Periods at the end of each 10s block, except those that end segments 1 and 3.
    words = transcript(50, sentence_ends={9, 29, 49})
    assert surviving_ids(words, 10, 45) == [0, 2, 4]


def test_segment_end_beyond_transcript_is_clamped_instead_of_crashing():
    words = transcript(20, sentence_ends={19})
    segments = s2_segment.run(words, 25, None, {"duration": 24})
    assert len(segments) == 1
    assert segments[0].end_word == len(words) - 1


def test_build_punctuation_index_lists_every_punctuated_word():
    words = make_words([("a", 0, 1), ("b.", 1, 2), ("c?", 2, 3), ("d", 3, 4), ("e!", 4, 5), ("f;", 5, 6)])
    indices, end_times = s2_segment.build_punctuation_index(words)
    assert indices == [1, 2, 4, 5]
    assert end_times == [2, 3, 5, 6]


def test_find_preceding_punctuation_is_backward_only_and_inclusive():
    end_times = [2.0, 7.0, 12.0]
    assert s2_segment.find_preceding_punctuation(end_times, 1.0) is None
    assert s2_segment.find_preceding_punctuation(end_times, 2.0) == 0
    assert s2_segment.find_preceding_punctuation(end_times, 11.99) == 1
    assert s2_segment.find_preceding_punctuation(end_times, 50.0) == 2
