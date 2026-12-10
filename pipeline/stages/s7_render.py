"""Stage 7: final render. Library glue — pure execution of upstream decisions.

Given a ValidatedRenderRequest (bundles the clip-type decision and, if TRACK,
the smoothed crop path), drives ffmpeg_ops + captions to produce the final
9:16 file.
"""

from pathlib import Path

from pipeline.adapters import captions, ffmpeg_ops
from pipeline.config import OUTPUT_DIR
from pipeline.schemas import ValidatedRenderRequest


def run(video_path: Path, request: ValidatedRenderRequest, output_name: str) -> Path:
    """Render one clip. video_path/output_name stay separate arguments - they're
    filesystem concerns, not pipeline data, unlike everything in `request`.
    request.check_track_requirements already guarantees crop_path/crop_w/crop_h
    are present when request.clip_type == "TRACK", so this stage doesn't
    re-check it."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    reframed_path = OUTPUT_DIR / f"{output_name}.reframed.mp4"

    if request.clip_type == "TRACK":
        ffmpeg_ops.dynamic_crop(video_path, reframed_path, request.crop_w, request.crop_h, request.crop_path) # pyright: ignore[reportArgumentType]
    else:
        ffmpeg_ops.letterbox(video_path, reframed_path)

    srt_path = OUTPUT_DIR / f"{output_name}.srt"
    captions.write_srt(request.words, srt_path)

    final_path = OUTPUT_DIR / f"{output_name}.mp4"
    captions.burn_in(reframed_path, srt_path, final_path)
    return final_path
