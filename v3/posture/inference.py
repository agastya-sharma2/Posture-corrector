import json
from pathlib import Path
from typing import Optional

from camera.camera_manager import CameraManager
from vision.movenet import MoveNet
from vision.landmarks import PoseLandmarks

from posture.angles import (
    calculate_neck_angle,
    calculate_arm_angle,
    calculate_head_angle,
)
from posture.calibration_collector import CalibrationCollector
from posture.analyzer import analyze_posture
from posture.profile_manager import save_profile, load_profile

from ml.classifier import PostureClassifier
from ml.prediction_smoother import PredictionSmoother

from vision.visualization import draw_selected_landmarks


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "movenet_thunder.tflite"
PROFILE_PATH = PROJECT_ROOT / "data" / "profiles" / "default.json"

CONFIDENCE_THRESHOLD = 0.25


class PostureInference:

    def __init__(self):
        self.camera = None
        self.pose_detector = None
        self.calibration = None
        self.classifier = None
        self.smoother = None
        self.is_running = False

    def start(self):
        """Initialize all components and prepare for inference."""

        if self.is_running:
            return

        self.pose_detector = MoveNet(
            model_path=str(MODEL_PATH),
            num_threads=2
        )

        self.classifier = PostureClassifier()
        self.smoother = PredictionSmoother(window_size=5)

        self.camera = CameraManager()

        try:
            self.camera.start()

            self.calibration = self._load_or_create_calibration()

            self.is_running = True
            print("Posture inference engine started.")

        except Exception:
            self.camera.stop()
            self.camera = None
            raise

    def stop(self):
        """Release camera resources and stop inference."""

        if self.camera is not None:
            self.camera.stop()
            self.camera = None

        self.is_running = False
        print("Posture inference engine stopped.")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()
    
    def _calibrate(self):
        collector = CalibrationCollector(
            target_samples=10,
            min_samples=5
        )

        print("\nCalibration starting.")
        print("Sit in your normal, comfortable working posture.")
        print("Collecting 10 valid samples...\n")

        while not collector.is_complete():
            frame = self.camera.capture_frame()
            landmarks = self.pose_detector.detect(frame)

            pose = PoseLandmarks(
                keypoints=landmarks,
                image_width=frame.shape[1],
                image_height=frame.shape[0],
                confidence_threshold=CONFIDENCE_THRESHOLD
            )

            angles = [
                calculate_neck_angle(pose),
                calculate_arm_angle(pose),
                calculate_head_angle(pose)
            ]

            if collector.add_sample(angles):
                print(f"Accepted sample: {len(collector.samples)}/10")
            else:
                print("Invalid sample. Trying again.")

        return collector.get_calibration()
    
    def _load_or_create_calibration(self):
        if PROFILE_PATH.exists() and PROFILE_PATH.stat().st_size > 0:
            try:
                calibration, _settings = load_profile(PROFILE_PATH)
                print("Existing calibration loaded.")
                return calibration

            except (ValueError, KeyError, json.JSONDecodeError) as error:
                print(f"Could not load profile: {error}")

        calibration = self._calibrate()
        save_profile(PROFILE_PATH, calibration)

        print("Calibration saved.")
        return calibration

    def process_frame(self):
        """Capture and analyze one frame, returning structured results."""

        if not self.is_running:
            raise RuntimeError(
                "Inference engine is not running. Call start() first."
            )

        frame = self.camera.capture_frame()
        landmarks = self.pose_detector.detect(frame)

        annotated_frame = draw_selected_landmarks(
            frame,
            landmarks,
            confidence_threshold=CONFIDENCE_THRESHOLD,
        )

        pose = PoseLandmarks(
            keypoints=landmarks,
            image_width=frame.shape[1],
            image_height=frame.shape[0],
            confidence_threshold=CONFIDENCE_THRESHOLD
        )

        analysis = analyze_posture(pose, self.calibration)

        if not analysis.is_valid:
            return {
                "is_valid": False,
                "reason": analysis.reason,
                "prediction": None,
                "features": None,
                "frame": annotated_frame,
            }

        raw_prediction = self.classifier.predict(analysis.features)
        prediction = self.smoother.update(raw_prediction)

        return {
            "is_valid": True,
            "reason": None,
            "prediction": prediction,
            "features": analysis.features,
            "frame": annotated_frame,
        }
