
import cv2
import numpy as np


# MoveNet landmark indices
LANDMARK_INDICES = {
    "nose": 0,
    "right_eye": 2,
    "right_ear": 4,
    "right_shoulder": 6,
    "right_elbow": 8,
    "right_wrist": 10,
}

# Connections relevant to our angle calculations
CONNECTIONS = [
    ("nose", "right_ear"),
    ("right_eye", "right_shoulder"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
]


def draw_selected_landmarks(
    frame: np.ndarray,
    keypoints: np.ndarray,
    confidence_threshold: float = 0.25,
    show_labels: bool = False,
) -> np.ndarray:
    """
    Draw our six selected MoveNet landmarks and their connections.

    Green = confidence meets threshold.
    Red   = confidence below threshold.

    Returns an annotated copy of the original frame.
    """

    if frame is None or frame.ndim != 3:
        raise ValueError("frame must be a valid color image")

    if keypoints.shape != (17, 3):
        raise ValueError("keypoints must have shape (17, 3)")

    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be between 0 and 1")

    annotated = frame.copy()

    height, width = frame.shape[:2]
    points = {}

    # Extract selected landmarks
    for name, index in LANDMARK_INDICES.items():
        x, y, confidence = keypoints[index]

        if not np.all(np.isfinite([x, y, confidence])):
            points[name] = None
            continue

        if not 0 <= confidence <= 1:
            points[name] = None
            continue

        if not (0 <= x < width and 0 <= y < height):
            points[name] = None
            continue

        points[name] = (
            int(round(x)),
            int(round(y)),
            float(confidence),
        )

    # Draw connections first so they appear behind the points
    for start_name, end_name in CONNECTIONS:
        start = points[start_name]
        end = points[end_name]

        if start is None or end is None:
            continue

        start_color = (
            (0, 255, 0)
            if start[2] >= confidence_threshold
            else (0, 0, 255)
        )

        end_color = (
            (0, 255, 0)
            if end[2] >= confidence_threshold
            else (0, 0, 255)
        )

        # Red connection if either landmark has low confidence
        line_color = (
            (0, 255, 0)
            if (
                start[2] >= confidence_threshold
                and end[2] >= confidence_threshold
            )
            else (0, 0, 255)
        )

        cv2.line(
            annotated,
            start[:2],
            end[:2],
            line_color,
            thickness=2,
        )

    # Draw landmarks and confidence labels
    for name, point in points.items():
        if point is None:
            continue

        x, y, confidence = point

        color = (
            (0, 255, 0)
            if confidence >= confidence_threshold
            else (0, 0, 255)
        )

        cv2.circle(
            annotated,
            (x, y),
            radius=6,
            color=color,
            thickness=-1,
        )

        if show_labels:
            label = f"{name}: {confidence:.2f}"

            cv2.putText(
                annotated,
                label,
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                thickness=1,
                lineType=cv2.LINE_AA,
            )

    return annotated
