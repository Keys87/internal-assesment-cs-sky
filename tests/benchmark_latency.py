"""End-to-end latency benchmark. Not a pass/fail test: it times each stage of
the full pipeline on one source video and prints/logs the totals, so the run
can be quoted as a baseline.

    python tests/benchmark_latency.py path/to/video.mp4 --runtime 30

Mirrors main.py's stage order but skips its interactive length prompt.
Needs the FreeLLMAPI proxy running and FREELLMAPI_KEY set, ffmpeg on PATH, and the project's models, same as main.py."""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pipeline.config as config  # noqa: E402
from pipeline.adapters import detector, ffmpeg_ops, frame_sampler  # noqa: E402
from pipeline.schemas import ValidatedRenderRequest  # noqa: E402
from pipeline.stages import (  # noqa: E402
    s0_ingest, s1_transcribe, s2_segment, s3_score, s4_select, s5_clip_type, s6_reframe, s7_render,
)


def main():
    parser = argparse.ArgumentParser(description="Time every pipeline stage on one video")
    parser.add_argument("source", help="Local video path or URL")
    parser.add_argument("--runtime", type=int, choices=[15, 30, 60], default=30, help="Target clip length in seconds")
    args = parser.parse_args()

    timings: dict[str, float] = {}
    clip_count = 0
    total_start = time.perf_counter()

    def timed(name, fn, *a, **kw):
        t0 = time.perf_counter()
        result = fn(*a, **kw)
        timings[name] = timings.get(name, 0.0) + time.perf_counter() - t0
        return result

    ingested = timed("ingest", s0_ingest.run, args.source)
    metadata = ingested["metadata"]
    words = timed("transcribe", s1_transcribe.run, ingested["audio_path"])
    segments = timed("segment", s2_segment.run, words, video_runtime=args.runtime,
                     video_path=ingested["video_path"], metadata=metadata)
    scored = timed("score", s3_score.run, segments, words)
    refined, unrefined = timed("select", s4_select.run, scored)

    frame_width, frame_height = metadata["width"], metadata["height"]
    crop_h = frame_height
    crop_w = min(frame_width, round(crop_h * config.OUTPUT_WIDTH / config.OUTPUT_HEIGHT))

    for clip in refined + unrefined:
        clip_count += 1
        cut_path = config.INTERMEDIATE_DIR / f"clip_{clip.id}.cut.mp4"
        timed("render:cut", ffmpeg_ops.cut, ingested["video_path"], clip.start, clip.end, cut_path)

        def detect_all():
            return [
                {"frame_index": i, "timestamp": ts, "detections": detector.detect_people(frame)}
                for i, ts, frame in frame_sampler.sample_frames(cut_path, config.FRAME_SAMPLE_INTERVAL)
            ]

        frame_detections = timed("render:detect", detect_all)
        decision = timed("render:clip_type", s5_clip_type.run, frame_detections)
        clip_words = [{**w, "start": w["start"] - clip.start, "end": w["end"] - clip.start}
                      for w in words[clip.start_word:clip.end_word + 1]]

        if decision.clip_type == "TRACK":
            crop_path = timed("render:reframe", s6_reframe.run, frame_detections, frame_width, crop_w)
            request = ValidatedRenderRequest(clip_type="TRACK", crop_path=crop_path,
                                             crop_w=crop_w, crop_h=crop_h, words=clip_words)
        else:
            request = ValidatedRenderRequest(clip_type="LETTERBOX", words=clip_words)
        timed("render:encode", s7_render.run, cut_path, request, f"clip_{clip.id}")

    total = time.perf_counter() - total_start

    print(f"\nSource: {args.source}  ({metadata['duration']:.1f}s)   clips rendered: {clip_count}")
    print(f"{'stage':<20}{'seconds':>10}{'share':>8}")
    for name, seconds in timings.items():
        print(f"{name:<20}{seconds:>10.2f}{seconds / total:>8.0%}")
    print(f"{'TOTAL':<20}{total:>10.2f}  ({total / 60:.1f} min)")

    log = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "source": str(args.source),
        "source_duration_s": metadata["duration"],
        "target_runtime_s": args.runtime,
        "clips_rendered": clip_count,
        "stage_seconds": {k: round(v, 3) for k, v in timings.items()},
        "total_seconds": round(total, 3),
    }
    log_path = config.OUTPUT_DIR / f"latency_{datetime.now():%Y%m%d_%H%M%S}.json"
    log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"Log written to {log_path}")


if __name__ == "__main__":
    main()
