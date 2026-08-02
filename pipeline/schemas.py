"""Pydantic DTOs at each pipeline stage boundary.

STUDENT-OWNED — IA component 3 (architectural, not algorithmic; see CLAUDE.md).

Claude Code has intentionally NOT invented fields, types, or validators here.
Adapters in pipeline/adapters/ do not import this module — they return plain
dicts / local dataclasses — so the shapes below aren't pre-constrained by
choices made for library glue. Design each boundary from what the adjacent
stages actually need to pass, not from what an adapter happens to return.

For each boundary below, decide and document:
  - what fields are required vs. optional, and their types/units
      (e.g. are timestamps seconds-as-float, or ms-as-int? inclusive ranges?)
  - what invariants a validator should enforce
      (e.g. end > start, confidence in [0, 1], non-empty text)
  - whether the model is frozen/immutable once constructed
  - how a stage should react to a validation failure it receives from
      upstream (raise vs. skip vs. clamp) — this interacts with component 2's
      retry/state handling at the segmentation -> scoring boundary specifically

Boundaries needing a contract (per CLAUDE.md):
  1. segmentation -> scoring   (candidate segment handed to the LLM scorer)
  2. scoring -> dedupe/select  (scored segment, ranked/filtered)
  3. dedupe/select -> cut      (a segment chosen for rendering)
  4. cut -> reframe            (a cut clip handed to the crop-path stage)

Class skeletons only — fields are yours to define.
"""

from pydantic import BaseModel


class Segment(BaseModel):
    """A candidate segment produced by segmentation, before scoring."""
    # TODO(student): fields + validators


class ScoredSegment(BaseModel):
    """A segment after LLM scoring."""
    # TODO(student): fields + validators


class SelectedClip(BaseModel):
    """A segment chosen by selection/dedupe, ready to be cut."""
    # TODO(student): fields + validators


class CutClip(BaseModel):
    """A rendered (cut) clip, ready for the reframe stage."""
    # TODO(student): fields + validators
