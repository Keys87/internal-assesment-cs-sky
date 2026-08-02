"""Stage 7: final render. Library glue — pure execution of upstream decisions.

Given a decided clip type ("TRACK"/"LETTERBOX") and, if TRACK, a smoothed
crop path, drives ffmpeg_ops + captions to produce the final 9:16 file.
Makes no decisions of its own.
"""

from pathlib import Path

from pipeline.adapters import captions, ffmpeg_ops
from pipeline.config import OUTPUT_DIR


def run(
    video_path: Path,
    clip_type: str,
    words: list[dict],
    output_name: str,
    crop_path: list[tuple] | None = None,
    crop_w: int | None = None,
    crop_h: int | None = None,
) -> Path:
    """Render one clip. crop_path/crop_w/crop_h required when clip_type == "TRACK"."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    reframed_path = OUTPUT_DIR / f"{output_name}.reframed.mp4"

    if clip_type == "TRACK":
        if not crop_path or crop_w is None or crop_h is None:
            raise ValueError("TRACK rendering requires crop_path, crop_w, and crop_h")
        ffmpeg_ops.dynamic_crop(video_path, reframed_path, crop_w, crop_h, crop_path)
    elif clip_type == "LETTERBOX":
        ffmpeg_ops.letterbox(video_path, reframed_path)
    else:
        raise ValueError(f"Unknown clip_type: {clip_type!r} (expected 'TRACK' or 'LETTERBOX')")

    srt_path = OUTPUT_DIR / f"{output_name}.srt"
    captions.write_srt(words, srt_path)

    final_path = OUTPUT_DIR / f"{output_name}.mp4"
    captions.burn_in(reframed_path, srt_path, final_path)
    return final_path
