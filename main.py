"""CLI entry point. Runs pipeline stages in order up to --stop-after.

Per-clip render orchestration (bottom of main()): each ValidatedSelectedClip
from s4_select gets cut from the source video first, so frame sampling,
detection, s5_clip_type, and s6_reframe all operate on a file whose own
timeline already starts at 0 - matching what s6_reframe's clip-relative
rebasing and ffmpeg_ops.dynamic_crop()'s 't' expression both assume, with no
separate offset bookkeeping needed. Caption words are rebased the same way
(word timestamps - clip.start) since they're burned onto that same cut file.
"""

import argparse
from pathlib import Path

STOP_AFTER_CHOICES = ["ingest", "transcribe", "segment", "score", "select", "render"]


def main():
    parser = argparse.ArgumentParser(description="Long-form to short-form video pipeline")
    parser.add_argument("source", help="Local video path or a URL")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for intermediate and output files (default: data/ under the project root)",
    )
    parser.add_argument(
        "--stop-after",
        choices=STOP_AFTER_CHOICES,
        default="render",
        help="Stop after this stage (default: run the full pipeline)",
    )
    args = parser.parse_args()

    import pipeline.config as config

    if args.output_dir:
        base = Path(args.output_dir)
        config.INTERMEDIATE_DIR = base / "intermediate"
        config.OUTPUT_DIR = base / "output"
        config.INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Imported after the config override above, so adapters/stages that do
    # `from pipeline.config import ...` at module load time pick it up.
    from pipeline import score_cache
    from pipeline.adapters import detector, ffmpeg_ops, frame_sampler
    from pipeline.schemas import ValidatedRenderRequest
    from pipeline.stages import (
        s0_ingest,
        s1_transcribe,
        s2_segment,
        s3_score,
        s4_select,
        s5_clip_type,
        s6_reframe,
        s7_render,
    )

    ingested = s0_ingest.run(args.source)
    print(f"[ingest] video={ingested['video_path']} audio={ingested['audio_path']}")
    if args.stop_after == "ingest":
        return

    words = s1_transcribe.run(ingested["audio_path"])
    print(f"[transcribe] {len(words)} words")
    if args.stop_after == "transcribe":
        return

    video_length_choice = input("Video length:\n1) 15s\n2) 30s\n3) 60s\nChoice e.g 1: ")
    match video_length_choice.strip():
        case "1":
            video_runtime = 15
        case "2":
            video_runtime = 30
        case "3":
            video_runtime = 60
        case _:
            raise ValueError(f"Unsupported video length choice: {video_length_choice!r}")

    segments = s2_segment.run(
        words,
        video_runtime=video_runtime,
        video_path=ingested["video_path"],
        metadata=ingested["metadata"]
    )
    print(f"[segment] {len(segments)} candidate segments")
    if args.stop_after == "segment":
        return

    scores_path = config.INTERMEDIATE_DIR / f"{Path(ingested['audio_path']).stem}.scores.json"
    scored = score_cache.run(segments, words, scores_path, s3_score.run)
    print(f"[score] {sum(len(pool) for pool in scored)} scored segments")
    if args.stop_after == "score":
        return

    selected = s4_select.run(scored)
    print(f"[select] {sum(len(pool) for pool in selected)} selected clips")
    if args.stop_after == "select":
        return

    refined, unrefined = selected
    clips = refined + unrefined

    frame_width = ingested["metadata"]["width"]
    frame_height = ingested["metadata"]["height"]
    # Full source height, 9:16-proportioned width - the largest vertical slice
    # of this source that fits the output aspect ratio. Clamped to the source's
    # own width in case a narrow source can't fit a full 9:16 crop at all.
    crop_h = frame_height
    crop_w = min(frame_width, round(crop_h * config.OUTPUT_WIDTH / config.OUTPUT_HEIGHT))

    rendered = []
    for clip in clips:
        cut_path = config.INTERMEDIATE_DIR / f"clip_{clip.id}.cut.mp4"
        ffmpeg_ops.cut(ingested["video_path"], clip.start, clip.end, cut_path)

        frame_detections = [
            {"frame_index": frame_index, "timestamp": timestamp, "detections": detector.detect_people(frame)}
            for frame_index, timestamp, frame in frame_sampler.sample_frames(cut_path, config.FRAME_SAMPLE_INTERVAL)
        ]

        decision = s5_clip_type.run(frame_detections)

        # Clip-relative, matching the cut file's own 0-based timeline - same
        # rebasing s6_reframe.py does for crop-path timestamps, for the same
        # reason (captions burn onto this cut file, not the source).
        clip_words = [
            {**w, "start": w["start"] - clip.start, "end": w["end"] - clip.start}
            for w in words[clip.start_word:clip.end_word + 1]
        ]

        if decision.clip_type == "TRACK":
            crop_path = s6_reframe.run(frame_detections, frame_width, crop_w)
            request = ValidatedRenderRequest(
                clip_type="TRACK", crop_path=crop_path, crop_w=crop_w, crop_h=crop_h, words=clip_words,
            )
        else:
            request = ValidatedRenderRequest(clip_type="LETTERBOX", words=clip_words)

        final_path = s7_render.run(cut_path, request, f"clip_{clip.id}")
        rendered.append(final_path)
        print(f"[render] clip {clip.id}: {decision.clip_type} -> {final_path}")

    print(f"[render] {len(rendered)} clips rendered")


if __name__ == "__main__":
    main()
