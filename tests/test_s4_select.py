"""Dedupe and elbow-cut selection. Dedupe is called directly: s4_select.run()
applies elbow_cut first, and on a two-item pool elbow_cut keeps only the top
scorer, which would hide the dedupe behaviour under test."""

from pipeline.stages import s4_select
from tests.helpers import make_scored

A = dict(start=10.0, end=40.0, final_score=70.0, id=0)


def ids(segments):
    return [s.id for s in segments]


def test_a_and_b_both_retained_when_overlap_is_a_quarter_of_the_shorter_clip():
    a = make_scored(**A)
    b = make_scored(start=35.0, end=55.0, final_score=55.0, id=1)
    assert ids(s4_select.dedupe([a, b])) == [0, 1]


def test_a_wins_over_c_when_overlap_is_two_thirds_of_the_shorter_clip():
    a = make_scored(**A)
    c = make_scored(start=20.0, end=50.0, final_score=55.0, id=2)
    assert ids(s4_select.dedupe([a, c])) == [0]


def test_exactly_half_overlap_is_not_a_duplicate():
    a = make_scored(**A)
    b = make_scored(start=25.0, end=55.0, final_score=55.0, id=1)
    assert ids(s4_select.dedupe([a, b])) == [0, 1]


def test_overlap_is_measured_against_the_shorter_clip():
    # B sits entirely inside A: 20s of overlap is 100% of B but only 50% of A.
    a = make_scored(start=0.0, end=40.0, final_score=70.0, id=0)
    b = make_scored(start=10.0, end=30.0, final_score=55.0, id=1)
    assert ids(s4_select.dedupe([a, b])) == [0]


def test_higher_scoring_later_segment_displaces_earlier_one():
    low = make_scored(start=10.0, end=40.0, final_score=40.0, id=0)
    high = make_scored(start=20.0, end=50.0, final_score=80.0, id=1)
    assert ids(s4_select.dedupe([low, high])) == [1]


def test_exact_score_tie_keeps_the_earlier_segment():
    first = make_scored(start=10.0, end=40.0, final_score=50.0, id=0)
    second = make_scored(start=20.0, end=50.0, final_score=50.0, id=1)
    assert ids(s4_select.dedupe([first, second])) == [0]


def test_refined_beats_unrefined_regardless_of_score():
    unrefined_high = make_scored(start=10.0, end=40.0, final_score=90.0, refined=False, id=0)
    refined_low = make_scored(start=20.0, end=50.0, final_score=10.0, refined=True, id=1)
    assert ids(s4_select.dedupe([unrefined_high, refined_low])) == [1]


def test_dedupe_of_empty_list():
    assert s4_select.dedupe([]) == []


def scored_pool(scores):
    return [make_scored(start=i * 100.0, end=i * 100.0 + 30.0, final_score=s, id=i) for i, s in enumerate(scores)]


def test_elbow_cut_keeps_everything_above_the_largest_gap():
    pool = scored_pool([70, 68, 67, 40, 39])
    assert [s.final_score for s in s4_select.elbow_cut(pool)] == [70, 68, 67]


def test_elbow_cut_tied_gaps_cut_at_the_earliest():
    pool = scored_pool([90, 80, 70, 60])
    assert [s.final_score for s in s4_select.elbow_cut(pool)] == [90]


def test_elbow_cut_on_two_items_keeps_only_the_top():
    assert [s.final_score for s in s4_select.elbow_cut(scored_pool([70, 55]))] == [70]


def test_elbow_cut_single_and_empty():
    assert len(s4_select.elbow_cut(scored_pool([50]))) == 1
    assert s4_select.elbow_cut([]) == []


def test_unrefined_pool_released_when_refined_selection_is_thin():
    refined = scored_pool([90, 40])
    unrefined = [make_scored(start=500.0, end=530.0, final_score=10.0, refined=False, id=9)]
    selected_refined, selected_unrefined = s4_select.run((refined, unrefined))
    assert ids(selected_refined) == [0]
    assert ids(selected_unrefined) == [9]


def test_unrefined_pool_withheld_when_refined_selection_is_large_enough():
    refined = scored_pool([90, 89, 88, 87, 20])
    unrefined = [make_scored(start=900.0, end=930.0, final_score=10.0, refined=False, id=9)]
    selected_refined, selected_unrefined = s4_select.run((refined, unrefined))
    assert len(selected_refined) == 4
    assert selected_unrefined == []
