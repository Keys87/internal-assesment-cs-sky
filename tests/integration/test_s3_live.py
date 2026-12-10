"""Live scoring checks against the real model behind the FreeLLMAPI proxy.
Deselected by default; run with `pytest -m integration`. Skipped when
FREELLMAPI_KEY is not set.

These measure two things only: reliability (same input scored repeatedly) and
rank-ordering (an objectively stronger transcript outscores a weaker one).
Neither claims to predict real-world virality."""

import time

import pytest

from pipeline.config import LLM_API_KEY
from pipeline.stages import s3_score

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not LLM_API_KEY, reason="FREELLMAPI_KEY is not set"),
]

PAUSE_BETWEEN_CALLS = 2.0  # seconds; free-tier upstream limits still apply behind the proxy

TRANSCRIPT = (
    "Everyone tells you to save ten percent of your income. That advice is wrong. "
    "The people who actually build wealth ignore the percentage and automate the habit, "
    "because willpower fails but a standing order does not. "
    "I set mine up once, four years ago, and I have not touched it since. "
    "So stop budgeting and start automating."
)


def score(transcript: str) -> dict:
    time.sleep(PAUSE_BETWEEN_CALLS)
    final = s3_score.compiled.invoke(s3_score.build_initial_state(transcript))
    assert final["outcome"] != "dropped", "model never produced a valid score"
    parsed = final["parsed_output"]
    parsed["rubric_total"] = sum(parsed[k] for k in s3_score.RUBRIC_KEYS)
    return parsed


def test_same_transcript_scored_five_times_differs_by_at_most_three_points():
    totals = [score(TRANSCRIPT)["rubric_total"] for _ in range(5)]
    assert max(totals) - min(totals) <= 3, f"rubric_totals across 5 runs: {totals}"


# Hand-built (strong, weak) pairs, each varying one rubric criterion.
# Drafts: replace or extend with your own pairs.
PAIRS = {
    "bold_frequency": (
        "Most startups do not fail because of competition. They fail because the founders lie to themselves. "
        "Your product is not almost ready. Nobody is waiting for it. Ship it broken or do not ship at all.",
        "Many startups face challenges. Some of these challenges come from competition and some from planning. "
        "It can be useful to think about readiness and to consider releasing a product at a suitable time.",
    ),
    "completeness": (
        "Here is the mistake I made with my first hire. I hired for skill and ignored attitude. "
        "Within three months the team was split. I let them go, rebuilt around values, and productivity doubled. "
        "The lesson: skill can be taught, attitude cannot.",
        "So the thing about hiring is that you really have to think about who you bring on, and when I did my "
        "first one I was looking at the skills and then there was this issue with the team and",
    ),
    "interpretability": (
        "Compound interest means you earn interest on your interest. Put in one thousand dollars at seven percent "
        "and after ten years you have nearly double, without adding a cent.",
        "Like I said before, that is why the second one matters so much more than the first one. "
        "You saw what happened with them last time, and it is going to be the same here.",
    ),
}


@pytest.mark.parametrize("criterion", list(PAIRS))
def test_stronger_transcript_outscores_weaker_one(criterion):
    strong, weak = PAIRS[criterion]
    strong_scores, weak_scores = score(strong), score(weak)
    assert strong_scores["rubric_total"] > weak_scores["rubric_total"], (
        f"{criterion}: strong={strong_scores['rubric_total']} weak={weak_scores['rubric_total']}"
    )
