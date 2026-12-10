"""Scored-segment cache: re-runs and crashes must not repeat finished work."""

import pytest

from pipeline import config, score_cache
from tests.helpers import make_scored

WORDS = [{"word": f"w{i}", "start": float(i), "end": float(i + 1), "probability": 0.9} for i in range(10)]


def segment(i):
    return make_scored(start=i * 10.0, end=i * 10.0 + 9.0, final_score=0.0, id=i)


class FakeScorer:
    def __init__(self, drop=(), fail_on=None):
        self.calls = []
        self.drop = set(drop)
        self.fail_on = fail_on

    def __call__(self, segments, words):
        (seg,) = segments
        self.calls.append(seg.id)
        if seg.id == self.fail_on:
            raise ConnectionError("proxy down")
        if seg.id in self.drop:
            return [], []
        return [make_scored(seg.start, seg.end, final_score=10.0 + seg.id, id=seg.id)], []


def test_second_run_reuses_every_result(tmp_path):
    path = tmp_path / "x.scores.json"
    scorer = FakeScorer()
    first = score_cache.run([segment(0), segment(1)], WORDS, path, scorer)
    again = FakeScorer()
    second = score_cache.run([segment(0), segment(1)], WORDS, path, again)

    assert scorer.calls == [0, 1]
    assert again.calls == []
    assert [s.final_score for s in second[0]] == [s.final_score for s in first[0]] == [10.0, 11.0]


def test_crash_partway_keeps_finished_segments(tmp_path):
    path = tmp_path / "x.scores.json"
    with pytest.raises(ConnectionError):
        score_cache.run([segment(0), segment(1), segment(2)], WORDS, path, FakeScorer(fail_on=1))

    resumed = FakeScorer()
    refined, _ = score_cache.run([segment(0), segment(1), segment(2)], WORDS, path, resumed)

    assert resumed.calls == [1, 2]
    assert len(refined) == 3


def test_dropped_segments_are_retried_not_cached(tmp_path):
    path = tmp_path / "x.scores.json"
    refined, unrefined = score_cache.run([segment(0), segment(1)], WORDS, path, FakeScorer(drop={1}))
    assert len(refined) == 1 and unrefined == []

    retry = FakeScorer()
    score_cache.run([segment(0), segment(1)], WORDS, path, retry)
    assert retry.calls == [1]


def test_changed_prompt_invalidates_the_cache(tmp_path, monkeypatch):
    path = tmp_path / "x.scores.json"
    score_cache.run([segment(0)], WORDS, path, FakeScorer())

    monkeypatch.setattr(config, "SYSTEM_PROMPT", config.SYSTEM_PROMPT + " changed")
    rescored = FakeScorer()
    score_cache.run([segment(0)], WORDS, path, rescored)

    assert rescored.calls == [0]


def test_unrefined_results_stay_in_the_unrefined_pool(tmp_path):
    path = tmp_path / "x.scores.json"

    def unrefined_scorer(segments, words):
        (seg,) = segments
        return [], [make_scored(seg.start, seg.end, 5.0, refined=False, id=seg.id)]

    score_cache.run([segment(0)], WORDS, path, unrefined_scorer)
    refined, unrefined = score_cache.run([segment(0)], WORDS, path, FakeScorer())

    assert refined == [] and [s.id for s in unrefined] == [0]
