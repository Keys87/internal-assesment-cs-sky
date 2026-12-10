from pipeline.config import K
import bisect
from pipeline.schemas import ValidatedSegment

def build_punctuation_index(words: list[dict]) -> tuple[list[int], list[float]]:
    """One pass over the whole transcript, collecting every punctuated word's
    index and end-time. bisect can then find the nearest punctuation to any
    boundary in O(log n), from anywhere in the transcript."""
    word_indices: list[int] = []
    end_times: list[float] = []
    for word_index, w in enumerate(words):
        if any(c in "?.!;" for c in w["word"]):
            word_indices.append(word_index)
            end_times.append(w["end"])
    return word_indices, end_times


def find_preceding_punctuation(end_times: list[float], target: float) -> int | None:
    """Position (into the punctuation index) of the last punctuation ending at
    or before `target`, or None if there is none.

    Deliberately backward-only rather than nearest-in-either-direction. A start
    boundary landing mid-sentence should back up to include that sentence from
    its beginning, which mirrors what the end snap does by reaching forward to
    finish the sentence it cut through - both extend outward to keep whole
    sentences. Snapping start FORWARD would instead discard the partial opening
    sentence, and (because it narrows the segment's word range) can leave the
    end snap's local window with no punctuation left to find at all."""
    insertion_index = bisect.bisect_right(end_times, target)
    if insertion_index == 0:
        return None
    return insertion_index - 1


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
    segments: list[Segment | ValidatedSegment] = [] # list of segments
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
    punctuation_word_index, punctuation_end_times = build_punctuation_index(words)

    eliminated_segments = []
    for segment_index, s in enumerate(segments):
        """
        ====== Independent start snap
        A clip should begin where the previous sentence finished, so the start
        boundary backs up to the last punctuation at or before its own raw grid
        position - searched across the whole transcript, since that punctuation
        usually sits BEFORE this segment's window and a local forward-looking
        window could never see it. Penalties mirror the end snap's tiers so
        both boundaries are treated alike.
        Segment 0 is skipped: its start is the start of the video, which is
        already a real boundary with no preceding sentence to snap to.
        """
        snapped_start_word = None
        if s.id != 0:
            punctuation_position = find_preceding_punctuation(punctuation_end_times, s.start)
            if punctuation_position is not None:
                snapped_start = punctuation_end_times[punctuation_position]
                "backward-only, so this is how far the clip was lengthened"
                drift = s.start - snapped_start

                if drift >= 15.0:
                    eliminated_segments.append(segment_index)
                    continue
                elif drift >= 3.0:
                    "+3.0 so this tier starts where the linear tier below left off"
                    "(at drift=3.0) instead of resetting to 0 - without it, a"
                    "drift of exactly 3.0 was penalised LESS than 2.99, worse"
                    "snaps scoring better than better ones across [3.0, ~4.73)"
                    s.score -= K*(drift - 3.0)**2 + 3.0
                else:
                    s.score -= drift

                "start at the punctuation's end, so the clip keeps the natural"
                "pause before its first word instead of clipping into it"
                s.start = snapped_start
                "the punctuated word belongs to the PREVIOUS sentence, so this"
                "clip's first word is the one after it"
                snapped_start_word = min(punctuation_word_index[punctuation_position] + 1, len(words) - 1)

        "find nearest end and start words"
        nearest_start_word = bisect.bisect_left(words, x=s.start, key=lambda w: w["end"])
        nearest_end_word = bisect.bisect_left(words, x=s.end, key=lambda w: w["end"])

        "clamps for bisect since bisect can output len(array) which when accessed ofc induces an error"
        if nearest_start_word == len(words):
            nearest_start_word = len(words) - 1
        if nearest_end_word == len(words):
            nearest_end_word = len(words) - 1
        if snapped_start_word is not None:
            "bisect would land on the punctuated word itself (its end IS s.start);"
            "the snap already worked out the right first word, so keep that"
            nearest_start_word = snapped_start_word
        s.start_word = nearest_start_word
        s.end_word = nearest_end_word

        "collect words with punctuations, keeping each one's real index into `words`"
        punctuations: list[dict[str, float]] = []
        punctuation_word_indices: list[int] = []
        for word_index in range(nearest_start_word, nearest_end_word + 1):
            w = words[word_index]
            if any(c in "?.!;" for c in w["word"]):
                punctuations.append(w)
                punctuation_word_indices.append(word_index)

        if not punctuations:
            print(f"[s2_segment] segment {s.id}: no punctuation in word window "
                f"[{nearest_start_word}:{nearest_end_word}], eliminated")
            eliminated_segments.append(segment_index)
            continue

        "find the nearest words with punctuation by searching for"
        "the nearest insertion point for the video_runtime in a list of ending seconds"
        insertion_index = bisect.bisect_left(punctuations, x=s.start + video_runtime, key=lambda w: w["end"])

        """Basically, bisect found the insertion point. But the timestamps before or after that point could
        still be closer
        """
        after_index = insertion_index if insertion_index < len(punctuations) else None
        before_index = insertion_index - 1 if insertion_index > 0 else None

        if after_index is None:
            nearest_punctuation_index = before_index
        elif before_index is None:
            nearest_punctuation_index = after_index
        else:
            after_distance = abs(punctuations[after_index]["end"] - (s.start + video_runtime))
            before_distance = abs(punctuations[before_index]["end"] - (s.start + video_runtime))
            nearest_punctuation_index = after_index if after_distance <= before_distance else before_index


        assert nearest_punctuation_index is not None
        nearest_punctuation = punctuations[nearest_punctuation_index]

        "translate the punctuations-list index back into a words-list index, since"
        "s.end_word must stay an index into `words` (same space as s.start_word)"
        nearest_punctuation_word_index = punctuation_word_indices[nearest_punctuation_index]

        "apply penalties based on the rules set in the plan"
        overshoot = (nearest_punctuation["end"] - s.start) - video_runtime
        if overshoot >= 3.0 and overshoot < 15.0:
            t = overshoot - 3.0
            "+3.0, same continuity fix as the start snap: without it, overshoot"
            "of exactly 3.0 scored better (0) than 2.99 (2.99) despite being worse"
            s.score -= K*t**2 + 3.0
            s.end_word = nearest_punctuation_word_index
            s.end = nearest_punctuation["end"]

            s.duration = s.end - s.start

        elif overshoot >= 15.0:
            eliminated_segments.append(segment_index) # flagged segment for elimination

        elif overshoot <= 3.0:
            s.score -= abs(overshoot) # the passing condition for a segment, its perfect enough if it pass this
            s.end_word = nearest_punctuation_word_index
            s.end = nearest_punctuation["end"]

            s.duration = s.end - s.start
        else:
            print(f"Segment {s.id} didn't pass any criteria set in the condition blocks") # Claude Code: Turn into a log message

        "now that both boundaries have moved independently they can cross, and"
        "ValidatedSegment refuses end <= start"
        if s.end <= s.start and segment_index not in eliminated_segments:
            eliminated_segments.append(segment_index)

    "delete in descending order so removing one segment doesn't shift the indices"
    "of the others still pending removal out from under this loop"
    for s_index in sorted(eliminated_segments, reverse=True):
        del segments[s_index]

    for s_index, s in enumerate(segments):
        validated_s = ValidatedSegment(start=s.start, end=s.end, duration=s.duration, id=s.id, start_word=s.start_word, end_word=s.end_word, score=s.score)
        segments[s_index] = validated_s

    return segments