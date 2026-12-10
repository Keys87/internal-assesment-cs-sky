"""YOLO / MediaPipe detection calls. Library glue — the call itself only.

What's done with detections (smoothing into a stable crop path, deciding
TRACK vs. LETTERBOX) is components 4 and 5 — not here.

Both detectors return the same shape: a list of
{"bbox": (x1, y1, x2, y2), "confidence": float} sorted by confidence desc.
"""

import mediapipe as mp
import numpy as np
from ultralytics import YOLO

from pipeline.config import YOLO_WEIGHTS

_yolo_model: YOLO | None = None
_face_detector = None

PERSON_CLASS_ID = 0  # COCO class index for "person"


def _get_yolo() -> YOLO:
    global _yolo_model
    if _yolo_model is None:
        _yolo_model = YOLO(YOLO_WEIGHTS)
    return _yolo_model


def detect_people(frame: np.ndarray) -> list[dict]:
    """Run YOLO person detection on a single frame."""
    model = _get_yolo()
    results = model.predict(frame, classes=[PERSON_CLASS_ID], verbose=False)

    detections = []
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append({
                "bbox": (x1, y1, x2, y2),
                "confidence": float(box.conf[0]),
            })
    return sorted(detections, key=lambda d: d["confidence"], reverse=True)


def _get_face_detector():
    global _face_detector
    if _face_detector is None:
        _face_detector = mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.5
        )
    return _face_detector


def detect_faces(frame: np.ndarray) -> list[dict]:
    """Run MediaPipe face detection on a single frame.

    Unused by default — whether faces should supplement person boxes depends
    on single- vs multi-speaker content, which is not yet confirmed (see
    CLAUDE.md "Content type"). Available for the student to wire in once
    that's settled.
    """
    detector = _get_face_detector()
    h, w = frame.shape[:2]
    rgb = frame[:, :, ::-1]
    results = detector.process(rgb)

    detections = []
    if results.detections:
        for det in results.detections:
            box = det.location_data.relative_bounding_box
            x1, y1 = box.xmin * w, box.ymin * h
            x2, y2 = x1 + box.width * w, y1 + box.height * h
            detections.append({
                "bbox": (x1, y1, x2, y2),
                "confidence": float(det.score[0]),
            })
    return sorted(detections, key=lambda d: d["confidence"], reverse=True)
