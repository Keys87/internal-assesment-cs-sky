from typing import Literal

from pydantic import BaseModel, model_validator


class ValidatedSegment(BaseModel):
    """A candidate segment produced by segmentation, before scoring."""
    start:float
    end:float
    duration:float
    id:int
    start_word:int
    end_word:int
    score:float = 0

    @model_validator(mode="after")
    def check_end_after_start(self):
        if self.end <= self.start:
            raise ValueError("end must be after start")
        return self
    @model_validator(mode="after")
    def check_duration(self):
        if self.duration < 0:
            raise ValueError("Duration is negative")
        return self


class ValidatedScoredSegment(ValidatedSegment):
    """A segment after LLM scoring"""
    bold_frequency: int
    completeness: int
    interpretability: int
    info_density: int
    reason: str
    rubric_total: int
    final_score: float
    refined: bool

    @model_validator(mode="after")
    def check_rubric_range(self):
        for name in ("bold_frequency", "completeness", "interpretability", "info_density"):
            value = getattr(self, name)
            if not (1 <= value <= 5):
                raise ValueError(f"{name} must be in [1, 5], got {value}")
        return self


class ValidatedSelectedClip(ValidatedScoredSegment):
    """A segment chosen by selection/dedupe, ready to be rendered. No new fields are added but
    objects will still be converted to maintain consistency."""
    pass


class ValidatedClipTypeDecision(BaseModel):
    """The TRACK/LETTERBOX decision from s5_clip_type.py."""
    clip_type: Literal["TRACK", "LETTERBOX"]


class ValidatedCropPoint(BaseModel):
    """why was this here again? FIND THE PURPOSE
    """
    timestamp: float
    crop_x: int

    @model_validator(mode="after")
    def check_non_negative(self):
        if self.timestamp < 0:
            raise ValueError("timestamp must be non-negative (clip-relative)")
        if self.crop_x < 0:
            raise ValueError("crop_x must be non-negative")
        return self


class ValidatedRenderRequest(BaseModel):
    """Bundles pipeline/stages/s7_render.py's inputs"""
    clip_type: Literal["TRACK", "LETTERBOX"]
    crop_path: list[ValidatedCropPoint] = []
    crop_w: int | None = None
    crop_h: int | None = None
    words: list[dict]

    @model_validator(mode="after")
    def check_track_requirements(self):
        if self.clip_type == "TRACK" and (
            not self.crop_path or self.crop_w is None or self.crop_h is None
        ):
            raise ValueError("TRACK rendering requires crop_path, crop_w, and crop_h")
        return self
