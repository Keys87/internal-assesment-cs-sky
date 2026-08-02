"""Stage 4: dedupe + top-N selection. Not one of the five protected components,
but the overlap/dedupe rule is still a judgment call — left to the student
rather than defaulted by Claude Code.

Contract:
    Input:  scored segments from pipeline/stages/s3_score.py
    Output: selected clips (design via pipeline/schemas.py as SelectedClip objects)

Design questions:
    - what counts as "overlapping" segments (time overlap threshold?) and
      which one wins when two overlap
    - how many clips to keep (fixed N? score threshold?)
"""


def run(scored_segments: list) -> list:
    raise NotImplementedError(
        "Selection/dedupe rule not yet decided - student-owned judgment call. "
        "See module docstring for the contract."
    )
