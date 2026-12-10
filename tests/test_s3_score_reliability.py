"""Component 2 reliability: how the LangGraph handler copes with malformed LLM
output. Uses a scripted fake model, so no API call is made. This tests the
handling of an unreliable component, not the quality of the scores."""

import json

import pytest

from pipeline.schemas import ValidatedSegment
from pipeline.stages import s3_score
from tests.helpers import valid_scores

GOOD = valid_scores()


def run_graph(transcript: str = "hello world."):
    return s3_score.compiled.invoke(s3_score.build_initial_state(transcript))


@pytest.mark.parametrize("parsed", [
    {"bold_frequency": 3, "interpretability": 3, "info_density": 3, "reason": "x"},
    {"bold_frequency": True, "completeness": 3, "interpretability": 3, "info_density": 3, "reason": "x"},
    {"bold_frequency": 0, "completeness": 3, "interpretability": 3, "info_density": 3, "reason": "x"},
    {"bold_frequency": 3, "completeness": 6, "interpretability": 3, "info_density": 3, "reason": "x"},
    {"bold_frequency": 3.5, "completeness": 3, "interpretability": 3, "info_density": 3, "reason": "x"},
    ["not", "a", "dict"],
    None,
])
def test_is_valid_output_rejects_malformed(parsed):
    assert s3_score.is_valid_output(parsed) is False


def test_is_valid_output_accepts_valid():
    assert s3_score.is_valid_output({"bold_frequency": 3, "completeness": 1, "interpretability": 5, "info_density": 3, "reason": "x"})


def test_missing_key_is_retried_not_crashed(install_fake_model):
    missing_completeness = json.loads(GOOD)
    del missing_completeness["completeness"]
    fake = install_fake_model([json.dumps(missing_completeness), GOOD, GOOD])

    final = run_graph()

    assert final["agent_retries"] == 1
    assert final["outcome"] == "refined"
    assert len(fake.calls) == 3


def test_retry_is_told_the_reply_was_malformed(install_fake_model):
    fake = install_fake_model(["not json at all", GOOD, GOOD])

    run_graph()

    second_call = fake.calls[1]
    assert second_call[-1].content == s3_score.RETRY_PROMPT


def test_non_json_reply_is_retried(install_fake_model):
    install_fake_model(["definitely not json", GOOD, GOOD])
    assert run_graph()["outcome"] == "refined"


def test_agent_exhausted_drops_segment(install_fake_model):
    install_fake_model(["bad"] * s3_score.MAX_AGENT_ATTEMPTS)

    final = run_graph()

    assert final["outcome"] == "dropped"
    assert final["parsed_output"] is None


def test_run_omits_dropped_segment(install_fake_model):
    install_fake_model(["bad"] * s3_score.MAX_AGENT_ATTEMPTS)
    segment = ValidatedSegment(start=0.0, end=10.0, duration=10.0, id=0, start_word=0, end_word=1)
    words = [{"word": " hi", "start": 0.0, "end": 1.0, "probability": 0.9},
             {"word": " there.", "start": 1.0, "end": 2.0, "probability": 0.9}]

    refined, unrefined = s3_score.run([segment], words)

    assert refined == [] and unrefined == []


def test_critique_exhausted_falls_back_to_pass1(install_fake_model):
    pass1 = valid_scores(bold_frequency=4)
    install_fake_model([pass1] + ["bad"] * s3_score.MAX_CRITIQUE_ATTEMPTS)

    final = run_graph()

    assert final["outcome"] == "unrefined"
    assert final["parsed_output"] == final["pass1_result"]
    assert final["parsed_output"]["bold_frequency"] == 4


def test_critique_result_replaces_pass1_when_valid(install_fake_model):
    install_fake_model([valid_scores(bold_frequency=2), valid_scores(bold_frequency=5)])

    final = run_graph()

    assert final["outcome"] == "refined"
    assert final["parsed_output"]["bold_frequency"] == 5


def test_non_string_content_is_treated_as_malformed(install_fake_model):
    install_fake_model([[{"type": "text", "text": GOOD}], GOOD, GOOD])

    final = run_graph()

    assert final["agent_retries"] == 1


def test_each_run_starts_from_fresh_state():
    a = s3_score.build_initial_state("one")
    b = s3_score.build_initial_state("two")
    a["messages"].append("leak")
    assert len(b["messages"]) == 1
    assert b["agent_retries"] == 0
