"""Stage 2: segmentation. STUDENT-OWNED — IA component 1.

Sentence/word-boundary snapping on top of sliding-window candidates. This is
claimed as original IA work — do not "improve" or replace this design
without flagging the change; the specific boundary-snapping approach is
being justified in the write-up.

Contract:
    Input:  a flat word list from pipeline/stages/s1_transcribe.py, i.e.
            list[{"word": str, "start": float, "end": float, "probability": float}]
    Output: candidate segments (design the return shape via pipeline/schemas.py
            — component 3 — as Segment objects, not raw dicts)

Design questions to resolve and document in the IA write-up:
    - sliding window size/stride over the word list — fixed duration? fixed
      word count? overlapping candidates? A fixed duration with 3s limit on each side.
    - what counts as a valid sentence/clause boundary to snap to (punctuation
      in Whisper output, pause duration between words, both?) both
    - how a candidate that can't be cleanly snapped is handled (drop? clamp
      to nearest boundary regardless of quality?) Need examples

Known limitation, noted for the write-up rather than fixed here: punctuation
search is restricted to each segment's own local window
(words[nearest_start_word:nearest_end_word+1]). A segment landing in the
middle of one long, unbroken sentence has no punctuation in its window even
though the sentence's actual end may be just a few words past the boundary.
Searching the full transcript for the nearest punctuation (bisect stays
O(log n) regardless of range) would let the existing distance-based penalty
handle that case naturally instead of needing a separate detector - deferred
as a future improvement, not implemented.
"""
from pipeline.config import K
import bisect
from typing import Callable

def binary_search_by_key(items: list, query, key: Callable) -> int:
    low = 0
    high = len(items) - 1

    while low <= high:
        mid = (low + high) // 2
        mid_value = key(items[mid])

        if mid_value == query:
            return mid
        elif mid_value < query:
            low = mid + 1
        else:
            high = mid - 1

    return -1


class Segment: # a class for video segment data
    def __init__(self, start, end, id, start_word, end_word) -> None:
        self.start:float = start
        self.end:float = end
        self.duration:float = end-start
        self.id:int = id
        self.start_word:int = start_word
        self.end_word:int = end_word
        self.score:float = 0


def run(words: list[dict], video_runtime: int | float, video_path: str, metadata) -> list:
    segments: list[Segment] = [] # list of segments
    segment_start = 0.0
    segment_end = 0.0
    segment_counter = 0 # segme
    video_runtime = float(video_runtime)

    """
    ====== Raw segment generation
    """
    duration = metadata["duration"]
    while segment_counter <= (duration // video_runtime):
        if segment_counter == 0:
            segment_start = 0.0
            segment_end = segment_start + video_runtime
            segments.append(Segment(segment_start, segment_end, 0, 0, 0))
        else:
            segment_start = segment_end
            segment_end = segment_start + video_runtime
            segments.append(Segment(segment_start, segment_end, len(segments), 0, 0))
        segment_counter += 1

    """
    ====== Fixing segments with cut sentences
    Find nearest word to the boundary of each segment
    From that word, try to find the nearest word with punctuation
    """
    eliminated_segments = []
    for segment_index, s in enumerate(segments):
        "find nearest end and start words"
        nearest_start_word = bisect.bisect_left(words, x=s.start, key=lambda w: w["end"])
        nearest_end_word = bisect.bisect_left(words, x=s.end, key=lambda w: w["end"])

        "clamps for bisect since bisect can output len(array) which when accessed ofc induces an error"
        "(fixed: clamp the locals themselves, since these are what the range() below actually uses -"
        " assigning the clamped value only into s.start_word/s.end_word didn't protect the loop)"
        if nearest_start_word == len(words):
            nearest_start_word = len(words) - 1
        if nearest_end_word == len(words):
            nearest_end_word = len(words) - 1
        s.start_word = nearest_start_word
        s.end_word = nearest_end_word

        "collect words with punctuations, keeping each one's real index into `words`"
        "(fixed: bisecting `punctuations` later returns a position within THIS list, not"
        " within `words` - need the original index kept alongside to translate back)"
        punctuations: list[dict[str, float]] = []
        punctuation_word_indices: list[int] = []
        for word_index in range(nearest_start_word, nearest_end_word + 1):
            w = words[word_index]
            if any(c in "?.!;" for c in w["word"]):
                punctuations.append(w)
                punctuation_word_indices.append(word_index)

        if not punctuations:
            # OPEN DESIGN QUESTION (not a bug - your call): this segment's word window
            # (words[nearest_start_word : nearest_end_word+1]) contains no punctuation at
            # all, so there is nothing to snap to. This is exactly the unresolved question
            # from the module docstring: "how a candidate that can't be cleanly snapped is
            # handled (drop? clamp to nearest boundary regardless of quality?)". Left as a
            # loud failure on purpose instead of a silent default - decide the fallback here.
            raise NotImplementedError(
                f"Segment {s.id}: no punctuation found in words[{nearest_start_word}:"
                f"{nearest_end_word + 1}]. Decide the fallback behavior (see module "
                f"docstring's open design question) before this can proceed."
            )

        "find the nearest words with punctuation by searching for"
        "the nearest insertion point for the video_runtime in a list of ending seconds"
        insertion_index = bisect.bisect_left(punctuations, x=video_runtime, key=lambda w: w["end"])

        "neighbor comparison: the insertion point only tells us where video_runtime WOULD"
        "go, not which existing punctuation is actually closest. Compare the candidate at"
        "the insertion point (the 'after' neighbor) against the one just before it (the"
        "'before' neighbor) and keep whichever is nearer - each side is None if it doesn't"
        "exist (insertion_index at either end of the list), so we only compare when both"
        "are actually available. `punctuations` is non-empty here (checked above), so at"
        "least one of the two always exists."
        after_index = insertion_index if insertion_index < len(punctuations) else None
        before_index = insertion_index - 1 if insertion_index > 0 else None

        if after_index is None:
            nearest_punctuation_index = before_index
        elif before_index is None:
            nearest_punctuation_index = after_index
        else:
            after_distance = abs(punctuations[after_index]["end"] - video_runtime)
            before_distance = abs(punctuations[before_index]["end"] - video_runtime)
            nearest_punctuation_index = after_index if after_distance <= before_distance else before_index

        "punctuations is non-empty here (checked above), so one of the two branches"
        "above always assigns a real index - this narrows the int | None type for the"
        "type checker and doubles as a runtime guard if that invariant is ever broken"
        assert nearest_punctuation_index is not None
        nearest_punctuation = punctuations[nearest_punctuation_index]
        "translate the punctuations-list index back into a words-list index, since"
        "s.end_word must stay an index into `words` (same space as s.start_word)"
        nearest_punctuation_word_index = punctuation_word_indices[nearest_punctuation_index]

        "apply penalties based on the rules set in the report"
        if (nearest_punctuation["end"] - video_runtime) >= 3.0 and (nearest_punctuation["end"] - video_runtime) < 15.0:
            t = nearest_punctuation["end"] - video_runtime - 3.0
            s.score -= K*t**2
            s.end_word = nearest_punctuation_word_index
            s.end = nearest_punctuation["end"]

            s.duration = s.end - s.start
            "eliminate the segment if the nearest punctuation is 15secs away from runtime"
        elif (nearest_punctuation["end"] - video_runtime) >= 15.0:
            eliminated_segments.append(segment_index) # flagged segment for elimination

        elif ((nearest_punctuation["end"] - video_runtime) <= 3.0):
            s.score -= abs(nearest_punctuation["end"] - video_runtime) # the passing condition for a segment, its perfect enough if it pass this
            s.end_word = nearest_punctuation_word_index
            s.end = nearest_punctuation["end"]

            s.duration = s.end - s.start
        else:
            raise Exception(f"Segment {s.id} didn't pass any criteria set in the condition blocks; Check") # Claude Code: Turn into a log message

    "delete in descending order so removing one segment doesn't shift the indices"
    "of the others still pending removal out from under this loop"
    for s_index in sorted(eliminated_segments, reverse=True):
        del segments[s_index]

    return segments