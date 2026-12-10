from pipeline.schemas import ValidatedScoredSegment, ValidatedSelectedClip

FLOODGATES_MIN = 3 # still a constant, i need to justify this probs. But I think we have done eno


def elbow_cut(segments: list[ValidatedScoredSegment]) -> list[ValidatedScoredSegment]:
    if len(segments) <= 1:
        return list(segments)

    ranked = sorted(segments, key=lambda s: s.final_score, reverse=True)

    cut_after = 0
    largest_gap = ranked[0].final_score - ranked[1].final_score
    for i in range(1, len(ranked) - 1):
        gap = ranked[i].final_score - ranked[i + 1].final_score
        if gap > largest_gap:
            largest_gap = gap
            cut_after = i

    return ranked[:cut_after + 1]


def overlap_membership(segment_a: ValidatedScoredSegment, segment_b: ValidatedScoredSegment) -> tuple[float, float]:
    """(degree_low, degree_high) for this pair's overlap."""
    intersection = abs(min(segment_a.end, segment_b.end) - max(segment_a.start, segment_b.start))
    max_possible_overlap = min(segment_a.duration, segment_b.duration)
    
    if max_possible_overlap <= 0:
        return 1.0, 0.0 # (degree_low, degree_high)
    
    degree_high = min(intersection, max_possible_overlap) / max_possible_overlap # the extent of which the two clips are overlapping
    degree_low = 1.0 - degree_high
    return degree_low, degree_high


def is_duplicate(segment_a: ValidatedScoredSegment, segment_b: ValidatedScoredSegment) -> bool:
    degree_low, degree_high = overlap_membership(segment_a, segment_b)
    return degree_high > degree_low


def wins(challenger: ValidatedScoredSegment, defendant: ValidatedScoredSegment) -> bool:
    """Does `challenger` displace `defendant` when the two are duplicates?

    `defendant` is always the earlier segment, so an exact score tie leaves it
    in place.
    """
    if challenger.refined != defendant.refined:
        return challenger.refined 
    return challenger.final_score > defendant.final_score


def dedupe(segments: list[ValidatedScoredSegment]) -> list[ValidatedScoredSegment]:
    if not segments:
        return []

    in_time_order = sorted(segments, key=lambda segment: segment.start)
    segments_kept = [in_time_order[0]]
    for segment in in_time_order[1:]:
        if is_duplicate(segments_kept[-1], segment):
            if wins(segment, segments_kept[-1]):
                segments_kept[-1] = segment
        else:
            segments_kept.append(segment)
    return segments_kept


def run(
    scored_segments: tuple[list[ValidatedScoredSegment], list[ValidatedScoredSegment]]
) -> tuple[list[ValidatedSelectedClip], list[ValidatedSelectedClip]]:
    refined, unrefined = scored_segments

    selected = dedupe(elbow_cut(refined))

    if len(selected) <= FLOODGATES_MIN:
        selected = dedupe(selected + unrefined)

    clips = [ValidatedSelectedClip(**s.model_dump()) for s in selected]

    # Restore the refined-first ordering that dedupe's time-sort discarded.
    

    return ([c for c in clips if c.refined]
            , [c for c in clips if not c.refined])
