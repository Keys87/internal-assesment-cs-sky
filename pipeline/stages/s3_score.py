import json
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from pipeline.config import (
    CRITIQUE_PROMPT,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_TEMPERATURE,
    MAX_AGENT_ATTEMPTS,
    MAX_CRITIQUE_ATTEMPTS,
    SYSTEM_PROMPT,
)
from pipeline.schemas import ValidatedScoredSegment, ValidatedSegment

RUBRIC_KEYS = ("bold_frequency", "completeness", "interpretability", "info_density")
REQUIRED_KEYS = set(RUBRIC_KEYS) | {"reason"}

# Appended to the message history on every failed check, so a retry is told
# what went wrong instead of being re-sent an identical prompt (which at
# temperature 0.2 would likely reproduce the same malformed reply).
# NOTE(student): reword freely, and move it to config.py next to
# SYSTEM_PROMPT/CRITIQUE_PROMPT if you want all prompt text in one place.
RETRY_PROMPT = (
    "This output is malformed, do not produce the same structure. "
    "Respond with valid JSON only, containing the keys "
    f"{', '.join(RUBRIC_KEYS)} (each an integer from 1 to 5) and reason (a string)."
)

_model = None


def get_model():
    # Built on first use rather than at import time, so this module can be
    # imported (and the graph tested with a fake model) without a provider
    # package or an API key present.
    global _model
    if _model is None:
        if not LLM_API_KEY:
            raise RuntimeError("FREELLMAPI_KEY must be set - check env/.env")
        _model = init_chat_model(
            # The OpenAI client requires a model string; "auto" hands the choice to the proxy's router.
            model="auto",
            model_provider="openai",
            base_url=LLM_BASE_URL,
            api_key=LLM_API_KEY,
            temperature=LLM_TEMPERATURE,
        )
    return _model


class State(MessagesState):
    phase: Literal["agent", "critique"]
    agent_retries: int
    critique_retries: int
    check_success: bool | None
    parsed_output: dict | None
    pass1_result: dict | None
    outcome: Literal["refined", "unrefined", "dropped"] | None


def build_initial_state(transcript: str) -> State:
    # A fresh dict AND a fresh message list per call, so no segment can ever
    # see another segment's messages or retry counts.
    return {
        "messages": [HumanMessage(transcript)],
        "phase": "agent",
        "agent_retries": 0,
        "critique_retries": 0,
        "check_success": None,
        "parsed_output": None,
        "pass1_result": None,
        "outcome": None,
    }


def agent_node(state: State):
    response = get_model().invoke([SystemMessage(SYSTEM_PROMPT)] + state["messages"])
    return {"messages": [response], "phase": "agent"}


def critique_node(state: State):
    # relies on state["messages"] already containing pass 1's response —
    # MessagesState accumulates, so this call sees it for free.
    # CRITIQUE_PROMPT is only sent on the first attempt (critique_retries==0).
    # On a retry, the history already ends with RETRY_PROMPT (appended by
    # check_node) — re-adding CRITIQUE_PROMPT on top would bury that
    # correction under an unrelated instruction, so a retry just re-invokes
    # on the history as-is.
    # agent_node prepends SYSTEM_PROMPT on every call; critique_node never did,
    # so pass 2 was being asked to "justify or revise the scores" against a
    # rubric it could not see. Prepending it here the same way agent_node
    # does keeps the rubric in context for both retries and the first attempt.
    if state["critique_retries"] == 0:
        response = get_model().invoke(
            [SystemMessage(SYSTEM_PROMPT)] + state["messages"] + [HumanMessage(CRITIQUE_PROMPT)]
        )
    else:
        response = get_model().invoke([SystemMessage(SYSTEM_PROMPT)] + state["messages"])
    return {"messages": [response], "phase": "critique"}


def is_valid_output(parsed) -> bool:
    if not isinstance(parsed, dict):
        return False
    if not REQUIRED_KEYS.issubset(parsed.keys()):
        return False
    for key in RUBRIC_KEYS:
        score = parsed[key]
        # bool is a subclass of int in Python, so `true`/`false` in the JSON
        # would otherwise validate as 1/0 — rejected explicitly.
        if isinstance(score, bool) or not isinstance(score, int):
            return False
        if not (1 <= score <= 5):
            return False
    return True


def check_node(state: State):
    # one node: parse as JSON, then (only if that succeeded) validate the
    # data inside. Serves both phases — it only looks at the most recent
    # message, not which phase produced it. On any failure, bumps the
    # retry counter for whichever phase is currently active — this is the
    # only place a failure is actually detected, so it's the only place
    # that can know to increment.
    raw = state["messages"][-1].content
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        # TypeError covers a non-str content payload (some providers return
        # a list of content blocks rather than a plain string).
        parsed = None

    if is_valid_output(parsed):
        return {"check_success": True, "parsed_output": parsed}

    if state["phase"] == "agent":
        return {
            "messages": [HumanMessage(RETRY_PROMPT)],
            "check_success": False,
            "parsed_output": None,
            "agent_retries": state["agent_retries"] + 1,
        }
    else:
        return {
            "messages": [HumanMessage(RETRY_PROMPT)],
            "check_success": False,
            "parsed_output": None,
            "critique_retries": state["critique_retries"] + 1,
        }


def snapshot_pass1(state: State):
    # keep pass 1's validated result before the critique pass can overwrite
    # parsed_output, so there is something to fall back to
    return {"pass1_result": state["parsed_output"], "phase": "critique"}


def refined_node(state: State):
    # both passes validated — parsed_output already holds the critique result
    return {"outcome": "refined"}


def exhausted_critique_node(state: State):
    # pass 1 already succeeded — fall back to it instead of dropping the segment
    return {"outcome": "unrefined", "parsed_output": state["pass1_result"]}


def exhausted_agent_node(state: State):
    # agent phase never produced a valid score at all — nothing to fall back to
    return {"outcome": "dropped", "parsed_output": None}


def check_result(state: State):
    if state["phase"] == "agent":
        retries_field = "agent_retries"
        limit = MAX_AGENT_ATTEMPTS
    else:
        retries_field = "critique_retries"
        limit = MAX_CRITIQUE_ATTEMPTS

    if state["check_success"]:
        if state["phase"] == "agent":
            return "snapshot_pass1"
        else:
            return "refined_node"
    else:
        if state[retries_field] >= limit:
            if state["phase"] == "agent":
                return "exhausted_agent_node"
            else:
                return "exhausted_critique_node"
        else:
            if state["phase"] == "agent":
                return "agent_node"
            else:
                return "critique_node"


graph = StateGraph(State)
graph.add_node(agent_node)
graph.add_node(critique_node)
graph.add_node(check_node)
graph.add_node(snapshot_pass1)
graph.add_node(refined_node)
graph.add_node(exhausted_critique_node)
graph.add_node(exhausted_agent_node)

graph.add_edge(START, "agent_node")
graph.add_edge("agent_node", "check_node")
graph.add_edge("critique_node", "check_node")
graph.add_conditional_edges("check_node", check_result)
graph.add_edge("snapshot_pass1", "critique_node")
graph.add_edge("refined_node", END)
graph.add_edge("exhausted_critique_node", END)
graph.add_edge("exhausted_agent_node", END)

compiled = graph.compile()


def segment_transcript(segment: ValidatedSegment, words: list[dict]) -> str:
    return "".join(w["word"] for w in words[segment.start_word:segment.end_word + 1]).strip()


def to_scored_segment(segment: ValidatedSegment, scores: dict, refined: bool) -> ValidatedScoredSegment:
    # DECISION(student): the four rubric criteria are combined by a plain sum
    # (range 4-20) and added to the segmentation score. Swap this line if you
    # want weights per criterion — nothing else depends on how it's combined.
    rubric_total = sum(scores[key] for key in RUBRIC_KEYS)
    return ValidatedScoredSegment(
        **segment.model_dump(),
        bold_frequency=scores["bold_frequency"],
        completeness=scores["completeness"],
        interpretability=scores["interpretability"],
        info_density=scores["info_density"],
        reason=scores["reason"],
        rubric_total=rubric_total,
        final_score=segment.score + rubric_total,
        refined=refined,
    )


def run(segments: list[ValidatedSegment], words: list[dict]) -> tuple[list[ValidatedScoredSegment], list[ValidatedScoredSegment]]:
    refined: list[ValidatedScoredSegment] = []
    unrefined: list[ValidatedScoredSegment] = []

    for segment in segments:
        final_state = compiled.invoke(build_initial_state(segment_transcript(segment, words)))

        if final_state["outcome"] == "dropped":
            continue

        scored = to_scored_segment(
            segment,
            final_state["parsed_output"],
            refined=final_state["outcome"] == "refined",
        )
        if scored.refined:
            refined.append(scored)
        else:
            unrefined.append(scored)

    return (refined, unrefined)
