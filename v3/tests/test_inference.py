import pytest

from posture.inference import PostureInference

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np


def test_inference_initial_state():
    inference = PostureInference()

    assert inference.camera is None
    assert inference.pose_detector is None
    assert inference.calibration is None
    assert inference.classifier is None
    assert inference.smoother is None
    assert inference.is_running is False


def test_process_frame_requires_start():
    inference = PostureInference()

    with pytest.raises(RuntimeError, match="Inference engine is not running"):
        inference.process_frame()

def create_running_inference():
    inference = PostureInference()
    inference.is_running = True

    inference.camera = Mock()
    inference.camera.capture_frame.return_value = np.zeros((480, 640, 3))

    inference.pose_detector = Mock()
    inference.pose_detector.detect.return_value = np.zeros((17, 3))

    inference.calibration = Mock()
    inference.classifier = Mock()
    inference.smoother = Mock()

    inference.classifier.predict.return_value = "raw prediction"

    prediction = SimpleNamespace(
        label="neutral",
        confidence=0.95,
        probabilities={
            "neutral": 0.95,
            "forward_head": 0.03,
            "slouched": 0.02,
        },
    )

    inference.smoother.update.return_value = prediction

    return inference, prediction


def test_process_frame_returns_valid_prediction(monkeypatch):
    inference, prediction = create_running_inference()

    features = {"neck_angle": 12.0}

    analysis = SimpleNamespace(
        is_valid=True,
        reason=None,
        features=features,
    )

    monkeypatch.setattr(
        "posture.inference.analyze_posture",
        lambda pose, calibration: analysis,
    )

    result = inference.process_frame()

    assert result["is_valid"] is True
    assert result["reason"] is None
    assert result["prediction"] is prediction
    assert result["features"] == features

    inference.classifier.predict.assert_called_once_with(features)
    inference.smoother.update.assert_called_once_with("raw prediction")

def test_process_frame_handles_invalid_analysis(monkeypatch):
    inference, _prediction = create_running_inference()

    analysis = SimpleNamespace(
        is_valid=False,
        reason="Insufficient landmark confidence",
        features=None,
    )

    monkeypatch.setattr(
        "posture.inference.analyze_posture",
        lambda pose, calibration: analysis,
    )

    result = inference.process_frame()

    assert result["is_valid"] is False
    assert result["reason"] == "Insufficient landmark confidence"
    assert result["prediction"] is None
    assert result["features"] is None

    inference.classifier.predict.assert_not_called()
    inference.smoother.update.assert_not_called()

def test_stop_releases_camera():
    inference = PostureInference()

    camera = Mock()
    inference.camera = camera
    inference.is_running = True

    inference.stop()

    camera.stop.assert_called_once()
    assert inference.camera is None
    assert inference.is_running is False

def test_start_cleans_up_if_camera_fails(monkeypatch):
    inference = PostureInference()

    camera = Mock()
    camera.start.side_effect = RuntimeError("Camera initialization failed")

    monkeypatch.setattr(
        "posture.inference.CameraManager",
        lambda: camera,
    )

    with pytest.raises(RuntimeError, match="Camera initialization failed"):
        inference.start()

    camera.stop.assert_called_once()
    assert inference.camera is None
    assert inference.is_running is False