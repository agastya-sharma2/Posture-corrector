from pathlib import Path

from camera.camera_manager import CameraManager
from vision.movenet import MoveNet

from posture.subject_manager import SubjectManager

from collect_data import run_collection_session


MODEL_PATH = Path(__file__).parent / "models" / "movenet_thunder.tflite"

TEST_CSV_PATH = (
    Path(__file__).parent
    / "data"
    / "test"
    / "test_dataset.csv"
)


def main():
    subject_id = "default"

    subject_manager = SubjectManager()

    calibration, _settings = subject_manager.load_calibration(
        subject_id
    )

    pose_detector = MoveNet(
        model_path=str(MODEL_PATH),
        num_threads=2,
    )

    with CameraManager() as camera:
        samples_saved = run_collection_session(
            camera=camera,
            pose_detector=pose_detector,
            calibration=calibration,
            subject_id=subject_id,
            posture_label="neutral",
            duration=10,
            countdown=3,
            csv_path=TEST_CSV_PATH,
        )

    print("\nHardware test finished.")
    print(f"Samples saved: {samples_saved}")
    print(f"CSV location: {TEST_CSV_PATH}")


if __name__ == "__main__":
    main()