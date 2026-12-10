"""DTO boundary checks: a malformed object must raise at construction, before
it can reach the next stage."""

import pytest
from pydantic import ValidationError

from pipeline.schemas import (
    ValidatedCropPoint,
    ValidatedRenderRequest,
    ValidatedScoredSegment,
    ValidatedSegment,
)

SEGMENT = dict(start=0.0, end=10.0, duration=10.0, id=0, start_word=0, end_word=3)
SCORED = dict(
    SEGMENT, bold_frequency=3, completeness=3, interpretability=3, info_density=3,
    reason="x", rubric_total=12, final_score=12.0, refined=True,
)


def test_segment_missing_end_raises():
    fields = {k: v for k, v in SEGMENT.items() if k != "end"}
    with pytest.raises(ValidationError):
        ValidatedSegment(**fields)


def test_segment_end_not_after_start_raises():
    with pytest.raises(ValidationError):
        ValidatedSegment(**{**SEGMENT, "end": 0.0})


def test_segment_negative_duration_raises():
    with pytest.raises(ValidationError):
        ValidatedSegment(**{**SEGMENT, "duration": -1.0})


def test_valid_segment_constructs():
    assert ValidatedSegment(**SEGMENT).end == 10.0


@pytest.mark.parametrize("field", ["bold_frequency", "completeness", "interpretability", "info_density"])
@pytest.mark.parametrize("bad", [0, 6])
def test_scored_segment_rubric_out_of_range_raises(field, bad):
    with pytest.raises(ValidationError):
        ValidatedScoredSegment(**{**SCORED, field: bad})


def test_track_request_without_crop_data_raises():
    with pytest.raises(ValidationError):
        ValidatedRenderRequest(clip_type="TRACK", words=[])


def test_letterbox_request_needs_no_crop_data():
    assert ValidatedRenderRequest(clip_type="LETTERBOX", words=[]).clip_type == "LETTERBOX"


@pytest.mark.parametrize("kwargs", [{"timestamp": -0.1, "crop_x": 0}, {"timestamp": 0.0, "crop_x": -1}])
def test_crop_point_negative_values_raise(kwargs):
    with pytest.raises(ValidationError):
        ValidatedCropPoint(**kwargs)
