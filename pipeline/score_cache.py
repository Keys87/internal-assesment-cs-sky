"""On-disk cache of scored segments. Library glue: wraps s3_score.run one
segment at a time, so a crash or a rate-limit abort partway through scoring
keeps every segment already scored, and a re-run only pays for the rest.

s3_score itself is untouched - this only calls its public run() on a
single-element list and stores what comes back.

A cached entry is reused only if the segment, its transcript text, both
prompts and the temperature are all unchanged. Segments that were dropped
(no valid score after all retries) are not cached, so a re-run retries them.
Delete the .scores.json file to force everything to be re-scored.
"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from pipeline import config
from pipeline.schemas import ValidatedScoredSegment, ValidatedSegment


def _key(segment: ValidatedSegment, words: list[dict]) -> str:
    text = "".join(w["word"] for w in words[segment.start_word:segment.end_word + 1])
    payload = json.dumps(
        [segment.model_dump(), text, config.SYSTEM_PROMPT, config.CRITIQUE_PROMPT, config.LLM_TEMPERATURE],
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run(
    segments: list[ValidatedSegment],
    words: list[dict],
    cache_path: Path,
    score_segments: Callable[[list[ValidatedSegment], list[dict]], tuple[list, list]],
) -> tuple[list[ValidatedScoredSegment], list[ValidatedScoredSegment]]:
    cache: dict = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    refined: list[ValidatedScoredSegment] = []
    unrefined: list[ValidatedScoredSegment] = []

    for segment in segments:
        key = _key(segment, words)
        entry = cache.get(key)
        if entry is None:
            scored_refined, scored_unrefined = score_segments([segment], words)
            if scored_refined:
                entry = {"refined": True, "scored": scored_refined[0].model_dump()}
            elif scored_unrefined:
                entry = {"refined": False, "scored": scored_unrefined[0].model_dump()}
            else:
                continue
            cache[key] = entry
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache), encoding="utf-8")

        scored = ValidatedScoredSegment(**entry["scored"])
        (refined if entry["refined"] else unrefined).append(scored)

    return refined, unrefined
