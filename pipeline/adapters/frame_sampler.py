"""Frame sampling from video. Library glue — no design decisions.

Yields every Nth frame. What's done with sampled frames (detection,
subject-position averaging) lives elsewhere.
"""

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


def sample_frames(
    video_path: Path,
    interval: int,
    start_time: float = 0.0,
    end_time: float | None = None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_index, timestamp_seconds, frame) for every Nth frame."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FRAME_COUNT) and cap.get(cv2.CAP_PROP_FPS)
    start_frame = int(start_time * fps) if fps else 0
    end_frame = int(end_time * fps) if (end_time is not None and fps) else None

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_index = start_frame

    try:
        while True:
            if end_frame is not None and frame_index >= end_frame:
                break
            ok, frame = cap.read()
            if not ok:
                break
            if (frame_index - start_frame) % interval == 0:
                timestamp = frame_index / fps if fps else 0.0
                yield frame_index, timestamp, frame
            frame_index += 1
    finally:
        cap.release()


def time_range_to_frame_range(start_time: float, end_time: float, fps: float) -> tuple[int, int]:
    return int(start_time * fps), int(end_time * fps)
