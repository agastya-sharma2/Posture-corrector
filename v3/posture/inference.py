import json
from pathlib import Path
from typing import Callable, Optional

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

class CalibrationCancelled(Exception):
    """Raised when calibration is cancelled before completion."""

class PostureInference:

    def __init__(self):
        self.camera = None
        self.pose_detector = None
        self.calibration = None
        self.classifier = None
        self.smoother = None
        self.is_running = False

    def start(self):
        """Initialize the model and camera without starting calibration."""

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
            self.is_running = True
            print("Posture inference engine initialized.")

        except Exception:
            self.camera.stop()
            self.camera = None
            raise


    def calibrate(
        self,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        cancel_callback: Optional[Callable[[], bool]] = None,
    ):
        """Collect posture samples, create a calibration, and save it."""

        if not self.is_running:
            raise RuntimeError(
                "Inference engine is not initialized. Call start() first."
            )

        collector = CalibrationCollector(
            target_samples=10,
            min_samples=5
        )

        while not collector.is_complete():

            # Check for cancellation before capturing another frame.
            if cancel_callback is not None and cancel_callback():
                raise CalibrationCancelled("Calibration was cancelled.")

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
                if progress_callback is not None:
                    progress_callback(
                        len(collector.samples),
                        collector.target_samples
                    )

        # Check once more before saving.
        if cancel_callback is not None and cancel_callback():
            raise CalibrationCancelled("Calibration was cancelled.")

        calibration = collector.get_calibration()

        # Only replace the existing profile after successful collection.
        save_profile(PROFILE_PATH, calibration)

        self.calibration = calibration
        self.smoother = PredictionSmoother(window_size=5)

        print("Calibration completed and saved.")

        return calibration


    def load_calibration(self):
        """Load an existing calibration profile if one is available."""

        if not self.is_running:
            raise RuntimeError(
                "Inference engine is not initialized. Call start() first."
            )

        if not PROFILE_PATH.exists() or PROFILE_PATH.stat().st_size == 0:
            return False

        try:
            calibration, _settings = load_profile(PROFILE_PATH)
            self.calibration = calibration
            print("Existing calibration loaded.")
            return True

        except (ValueError, KeyError, json.JSONDecodeError) as error:
            print(f"Could not load profile: {error}")
            return False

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

    def process_frame(self):
        """Capture and analyze one frame, returning structured results."""

        if not self.is_running:
            raise RuntimeError(
                "Inference engine is not running. Call start() first."
            )

        if self.calibration is None:
            raise RuntimeError(
                "Calibration is required before posture monitoring."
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
