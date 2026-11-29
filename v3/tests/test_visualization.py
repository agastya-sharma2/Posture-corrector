
import cv2
import numpy as np
import pytest

from vision.visualization import draw_selected_landmarks


def create_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


def create_keypoints():
    keypoints = np.zeros((17, 3), dtype=np.float32)

    # nose
    keypoints[0] = [320, 80, 0.9]

    # right eye
    keypoints[2] = [310, 90, 0.9]

    # right ear
    keypoints[4] = [300, 100, 0.9]

    # right shoulder
    keypoints[6] = [300, 200, 0.9]

    # right elbow
    keypoints[8] = [400, 250, 0.9]

    # right wrist
    keypoints[10] = [500, 300, 0.9]

    return keypoints


def test_returns_annotated_copy():
    frame = create_frame()
    keypoints = create_keypoints()

    result = draw_selected_landmarks(frame, keypoints)

    assert result is not frame
    assert result.shape == frame.shape
    assert np.any(result != frame)


def test_draws_low_confidence_landmarks_in_red():
    frame = create_frame()
    keypoints = create_keypoints()

    # Make right wrist confidence too low
    keypoints[10, 2] = 0.10

    result = draw_selected_landmarks(frame, keypoints)

    # OpenCV uses BGR, so red is (0, 0, 255)
    assert tuple(result[300, 500]) == (0, 0, 255)


def test_invalid_shape_raises_value_error():
    frame = create_frame()
    keypoints = np.zeros((10, 3), dtype=np.float32)

    with pytest.raises(ValueError):
        draw_selected_landmarks(frame, keypoints)


def test_invalid_frame_raises_value_error():
    keypoints = create_keypoints()

    with pytest.raises(ValueError):
        draw_selected_landmarks(None, keypoints)


def test_invalid_confidence_threshold_raises_value_error():
    frame = create_frame()
    keypoints = create_keypoints()

    with pytest.raises(ValueError):
        draw_selected_landmarks(
            frame,
            keypoints,
            confidence_threshold=1.5,
        )

def test_labels_can_be_enabled():
    frame = create_frame()
    keypoints = create_keypoints()

    without_labels = draw_selected_landmarks(
        frame,
        keypoints,
        show_labels=False,
    )

    with_labels = draw_selected_landmarks(
        frame,
        keypoints,
        show_labels=True,
    )

    assert np.any(with_labels != without_labels)