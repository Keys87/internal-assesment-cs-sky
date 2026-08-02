"""ffmpeg command construction + execution. Library glue only.

Takes coordinates/timestamps as input; never computes them. Cut, static
crop, letterbox, and dynamic (tracked) crop are all here — deciding WHICH
mode to use and WHERE to crop belongs to components 4 and 5.
"""

import subprocess
from pathlib import Path

from pipeline.config import OUTPUT_HEIGHT, OUTPUT_WIDTH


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
    subprocess.run(cmd, capture_output=True, text=True, check=True)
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
    subprocess.run(cmd, capture_output=True, text=True, check=True)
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
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return output_path


def dynamic_crop(
    video_path: Path,
    output_path: Path,
    crop_w: int,
    crop_h: int,
    x_position_path: list[tuple[float, int]],
) -> Path:
    """Crop with a moving x-position over time, then scale to output size.

    x_position_path: list of (timestamp_seconds, crop_x) control points,
    caller-supplied (component 4's smoothed output) — this function only
    renders it via ffmpeg's expression evaluation, it does not smooth it.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not x_position_path:
        raise ValueError("x_position_path must not be empty")

    expr_parts = []
    sorted_points = sorted(x_position_path)
    for i in range(len(sorted_points) - 1):
        t0, x0 = sorted_points[i]
        t1, x1 = sorted_points[i + 1]
        expr_parts.append(f"between(t,{t0},{t1})*({x0}+({x1}-{x0})*(t-{t0})/{max(t1 - t0, 1e-6)})")
    last_t, last_x = sorted_points[-1]
    x_expr = "+".join(expr_parts) + f"+gte(t,{last_t})*{last_x}" if expr_parts else str(last_x)

    vf = f"crop={crop_w}:{crop_h}:x='{x_expr}':y=0,scale={OUTPUT_WIDTH}:{OUTPUT_HEIGHT}"
    cmd = ["ffmpeg", "-y", "-i", str(video_path), "-vf", vf, "-c:a", "copy", str(output_path)]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return output_path
