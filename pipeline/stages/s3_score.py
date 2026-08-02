"""Stage 3: LLM highlight scoring. STUDENT-OWNED — IA component 2.

The rubric/prompt text itself is a SEPARATE concern from this component.
What's claimed as original IA work here is the retry/state-handling around
an unreliable component: malformed LLM JSON output, via LangGraph.

pipeline/adapters/groq_client.py makes the raw call and returns
{"content": <raw string, possibly malformed JSON>, "usage": {...}} with no
retry and no validation — that's deliberate, so this file owns all of it.

Contract:
    Input:  candidate segments from pipeline/stages/s2_segment.py
    Output: scored segments (design via pipeline/schemas.py — component 3 —
            as ScoredSegment objects)

Design questions to resolve and document in the IA write-up:
    - LangGraph state shape: what does a graph node see/mutate across retries?
    - retry policy on malformed JSON: max attempts, backoff, and what
      happens if all attempts are exhausted (drop the segment? assign a
      sentinel score?)
    - Groq free-tier rate limits: does state need to track/backoff on 429s
      separately from the malformed-JSON retry path?
    - the rubric prompt text goes here too, but is explicitly NOT the
      original-work claim — don't conflate writing a good prompt with the
      reliability engineering around it
"""


def run(segments: list) -> list:
    raise NotImplementedError(
        "LLM scoring reliability (LangGraph retry/state) is IA component 2 - "
        "student-owned. See module docstring for the contract."
    )
