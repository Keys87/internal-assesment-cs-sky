"""Stage 2: segmentation. STUDENT-OWNED — IA component 1.

Sentence/word-boundary snapping on top of sliding-window candidates. This is
claimed as original IA work — do not "improve" or replace this design
without flagging the change; the specific boundary-snapping approach is
being justified in the write-up.

Contract:
    Input:  a flat word list from pipeline/stages/s1_transcribe.py, i.e.
            list[{"word": str, "start": float, "end": float, "probability": float}]
    Output: candidate segments (design the return shape via pipeline/schemas.py
            — component 3 — as Segment objects, not raw dicts)

Design questions to resolve and document in the IA write-up:
    - sliding window size/stride over the word list — fixed duration? fixed
      word count? overlapping candidates?
    - what counts as a valid sentence/clause boundary to snap to (punctuation
      in Whisper output, pause duration between words, both?)
    - how a candidate that can't be cleanly snapped is handled (drop? clamp
      to nearest boundary regardless of quality?)
"""


def run(words: list[dict]) -> list:
    raise NotImplementedError(
        "Segmentation is IA component 1 - student-owned. See module docstring "
        "for the contract and design questions to resolve."
    )
