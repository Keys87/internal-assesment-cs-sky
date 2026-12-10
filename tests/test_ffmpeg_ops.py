"""Rendering glue for the tracked crop. The crop-x expression is checked by
evaluating it in Python; one test also renders a long path with real ffmpeg
(skipped when ffmpeg is not installed)."""

import random
import shutil
import subprocess

import pytest

from pipeline.adapters import ffmpeg_ops
from pipeline.config import OUTPUT_HEIGHT, OUTPUT_WIDTH
from pipeline.schemas import ValidatedCropPoint


def points(pairs):
    return [ValidatedCropPoint(timestamp=t, crop_x=x) for t, x in pairs]


def evaluate(expr: str, t: float) -> float:
    namespace = {
        "t": t,
        "if_": lambda cond, a, b: a if cond else b,
        "lt": lambda a, b: a < b,
        "gte": lambda a, b: a >= b,
    }
    return eval(expr.replace("if(", "if_("), {"__builtins__": {}}, namespace)


def max_nesting(expr: str) -> int:
    depth = deepest = 0
    for ch in expr:
        if ch == "(":
            depth += 1
            deepest = max(deepest, depth)
        elif ch == ")":
            depth -= 1
    return deepest


def test_expression_hits_every_control_point_exactly():
    random.seed(7)
    pts = points([(round(i * 0.2085, 4), random.randint(0, 875)) for i in range(120)])
    expr = ffmpeg_ops.crop_x_expression(pts)
    for p in pts:
        assert evaluate(expr, p.timestamp) == pytest.approx(p.crop_x, abs=1e-6)


def test_expression_interpolates_linearly_between_points():
    expr = ffmpeg_ops.crop_x_expression(points([(0.0, 100), (1.0, 300), (2.0, 200)]))
    assert evaluate(expr, 0.5) == pytest.approx(200)
    assert evaluate(expr, 1.5) == pytest.approx(250)


def test_expression_holds_first_and_last_position_outside_the_path():
    expr = ffmpeg_ops.crop_x_expression(points([(1.0, 100), (2.0, 300)]))
    assert evaluate(expr, 0.0) == 100
    assert evaluate(expr, 99.0) == 300


def test_expression_has_one_active_segment_at_a_boundary_instant():
    # A sum of inclusive between() terms would count the shared endpoint twice.
    expr = ffmpeg_ops.crop_x_expression(points([(0.0, 100), (1.0, 100), (2.0, 100)]))
    assert evaluate(expr, 1.0) == pytest.approx(100)


def test_single_point_is_a_constant():
    assert ffmpeg_ops.crop_x_expression(points([(0.0, 250)])) == "250"


def test_unsorted_points_are_sorted_first():
    expr = ffmpeg_ops.crop_x_expression(points([(2.0, 300), (0.0, 100), (1.0, 200)]))
    assert evaluate(expr, 0.5) == pytest.approx(150)


def test_nesting_depth_stays_small_for_long_paths():
    pts = points([(round(i * 0.01, 4), i % 800) for i in range(2000)])
    assert max_nesting(ffmpeg_ops.crop_x_expression(pts)) < 40


needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg/ffprobe not installed"
)


@needs_ffmpeg
def test_dynamic_crop_renders_a_path_longer_than_ffmpegs_expression_limit(tmp_path):
    source = tmp_path / "source.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=30", "-t", "3",
         "-pix_fmt", "yuv420p", str(source)],
        capture_output=True, check=True,
    )
    random.seed(3)
    pts = points([(round(i * 0.01, 4), random.randint(0, 875)) for i in range(300)])
    output = tmp_path / "out" / "cropped.mp4"

    ffmpeg_ops.dynamic_crop(source, output, 405, 720, pts)

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", str(output)],
        capture_output=True, text=True, check=True,
    )
    assert probe.stdout.strip() == f"{OUTPUT_WIDTH},{OUTPUT_HEIGHT}"
    assert list(output.parent.glob("*.ffilter")) == [], "temporary filter file must be cleaned up"
