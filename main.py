"""CLI entry point. Runs pipeline stages in order up to --stop-after.

Per-clip rendering (sampling detections for a clip, s5_clip_type +
s6_reframe + s7_render) is intentionally NOT wired here yet: it depends on
the SelectedClip shape from pipeline/schemas.py (component 3), which is not
yet designed, and on components 4/5, which are not yet implemented. Wiring
it now would mean guessing a schema on the student's behalf.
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
    from pipeline.stages import s0_ingest, s1_transcribe, s2_segment, s3_score, s4_select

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

    scored = s3_score.run(segments)
    print(f"[score] {len(scored)} scored segments")
    if args.stop_after == "score":
        return

    selected = s4_select.run(scored)
    print(f"[select] {len(selected)} selected clips")
    if args.stop_after == "select":
        return

    raise NotImplementedError(
        "Per-clip render orchestration (detection sampling -> s5_clip_type -> "
        "s6_reframe -> s7_render) is not wired yet - it depends on the "
        "SelectedClip schema (component 3) and components 4/5. "
        "See the main.py module docstring."
    )


if __name__ == "__main__":
    main()
