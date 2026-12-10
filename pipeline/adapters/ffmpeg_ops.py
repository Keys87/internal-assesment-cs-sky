"""ffmpeg command construction + execution. Library glue only.

Takes coordinates/timestamps as input; never computes them. Cut, static
crop, letterbox, and dynamic (tracked) crop are all here — deciding WHICH
mode to use and WHERE to crop belongs to components 4 and 5.
"""

import subprocess
import tempfile
from pathlib import Path

from pipeline.config import FFMPEG_TIMEOUT_SECONDS, OUTPUT_HEIGHT, OUTPUT_WIDTH
from pipeline.schemas import ValidatedCropPoint


def run_ffmpeg(cmd: list[str]) -> subprocess.CompletedProcess:
    """Run an ffmpeg command that starts with "ffmpeg".

    -nostdin plus stdin=DEVNULL stop ffmpeg from reading the parent's console,
    and the timeout kills it if it hangs instead of blocking the run forever
    (an encode finished but the process never exited, stalling main.py)."""
    cmd = [cmd[0], "-nostdin", *cmd[1:]]
    return subprocess.run(
        cmd, capture_output=True, text=True, check=True,
        stdin=subprocess.DEVNULL, timeout=FFMPEG_TIMEOUT_SECONDS,
    )


def cut(video_path: Path, start: float, end: float, output_path: Path, reencode: bool = False) -> Path:
    """Cut [start, end) seconds from video_path. Stream-copy by default (fast, keyframe-aligned)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = end - start
    cmd = ["ffmpeg", "-y", "-ss", str(start), "-i", str(video_path), "-t", str(duration)]
    if reencode:
        cmd += ["-c:v", "libx264", "-c:a", "aac"]
    else:
        cmd += ["-c", "copy"]
    cmd.append(str(output_path))
    run_ffmpeg(cmd)
    return output_path


def static_crop(
    video_path: Path,
    output_path: Path,
    crop_x: int,
    crop_y: int,
    crop_w: int,
    crop_h: int,
) -> Path:
    """Crop a fixed rectangle, then scale to OUTPUT_WIDTH x OUTPUT_HEIGHT."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    vf = f"crop={crop_w}:{crop_h}:{crop_x}:{crop_y},scale={OUTPUT_WIDTH}:{OUTPUT_HEIGHT}"
    cmd = ["ffmpeg", "-y", "-i", str(video_path), "-vf", vf, "-c:a", "copy", str(output_path)]
    run_ffmpeg(cmd)
    return output_path


def letterbox(video_path: Path, output_path: Path, blurred_background: bool = False) -> Path:
    """Scale-to-fit into OUTPUT_WIDTH x OUTPUT_HEIGHT with padding."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if blurred_background:
        vf = (
            f"[0:v]scale={OUTPUT_WIDTH}:{OUTPUT_HEIGHT},boxblur=20[bg];"
            f"[0:v]scale={OUTPUT_WIDTH}:-2:force_original_aspect_ratio=decrease[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2"
        )
        cmd = ["ffmpeg", "-y", "-i", str(video_path), "-filter_complex", vf, "-c:a", "copy", str(output_path)]
    else:
        vf = (
            f"scale={OUTPUT_WIDTH}:{OUTPUT_HEIGHT}:force_original_aspect_ratio=decrease,"
            f"pad={OUTPUT_WIDTH}:{OUTPUT_HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=black"
        )
        cmd = ["ffmpeg", "-y", "-i", str(video_path), "-vf", vf, "-c:a", "copy", str(output_path)]
    run_ffmpeg(cmd)
    return output_path


def dynamic_crop(
    video_path: Path,
    output_path: Path,
    crop_w: int,
    crop_h: int,
    x_position_path: list[ValidatedCropPoint],
) -> Path:
    """Crop with a moving x-position over time, then scale to output size.

    x_position_path: control points, caller-supplied (component 4's smoothed
    output, pipeline/stages/s6_reframe.py) — this function only renders it via
    ffmpeg's expression evaluation, it does not smooth it.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not x_position_path:
        raise ValueError("x_position_path must not be empty")

    vf = f"crop={crop_w}:{crop_h}:x='{crop_x_expression(x_position_path)}':y=0,scale={OUTPUT_WIDTH}:{OUTPUT_HEIGHT}"

    # Passed as a file, not -vf: a long path makes the filter string larger than
    # Windows' ~32k-character command-line limit.
    with tempfile.NamedTemporaryFile("w", suffix=".ffilter", dir=output_path.parent, delete=False, encoding="utf-8") as f:
        f.write(vf)
        script_path = Path(f.name)
    try:
        cmd = ["ffmpeg", "-y", "-i", str(video_path), "-filter_script:v", str(script_path), "-c:a", "copy", str(output_path)]
        run_ffmpeg(cmd)
    finally:
        script_path.unlink(missing_ok=True)
    return output_path


def crop_x_expression(points: list[ValidatedCropPoint]) -> str:
    """ffmpeg expression (in `t`) that linearly interpolates crop_x between points.

    Built as a balanced tree of if(lt(t, ...), left, right) rather than a sum of
    one between() term per segment: ffmpeg's expression parser nests roughly one
    level per added term and fails beyond about 96 terms ("Failed to configure
    input pad on Parsed_crop_0"), while a balanced tree is only log2(n) deep.
    Also gives exactly one active segment per instant. Before the first point
    the first x holds, after the last point the last x holds."""
    sorted_points = sorted(points, key=lambda p: p.timestamp)
    times = [round(p.timestamp, 4) for p in sorted_points]
    xs = [p.crop_x for p in sorted_points]
    if len(xs) == 1:
        return str(xs[0])

    def segments(lo: int, hi: int) -> str:
        if hi - lo == 1:
            dt = max(round(times[lo + 1] - times[lo], 4), 0.0001)
            return f"{xs[lo]}+({xs[lo + 1]}-{xs[lo]})*(t-{times[lo]})/{dt}"
        mid = (lo + hi) // 2
        return f"if(lt(t,{times[mid]}),{segments(lo, mid)},{segments(mid, hi)})"

    return (
        f"if(lt(t,{times[0]}),{xs[0]},"
        f"if(gte(t,{times[-1]}),{xs[-1]},{segments(0, len(xs) - 1)}))"
    )
