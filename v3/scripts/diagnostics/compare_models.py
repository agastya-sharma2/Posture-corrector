import cv2
import time
import gc

from vision.movenet import MoveNet
from vision.visualization import draw_selected_landmarks


IMAGE_PATH = "calibration_debug.jpg"

MODELS = {
    "Lightning": "models/movenet_lightning.tflite",
    "Thunder": "models/movenet_thunder.tflite",
}

LANDMARKS = {
    "right_shoulder": 6,
    "right_elbow": 8,
    "right_wrist": 10,
}

frame = cv2.imread(IMAGE_PATH)

if frame is None:
    raise FileNotFoundError(IMAGE_PATH)

print(f"Image loaded: {frame.shape}")

for name, path in MODELS.items():
    print(f"\n{'=' * 40}")
    print(f"Testing {name}")
    print("=" * 40)

    detector = MoveNet(
        model_path=path,
        num_threads=2
    )

    # Warm-up inference
    detector.detect(frame)

    times = []

    for _ in range(5):
        start = time.perf_counter()
        keypoints = detector.detect(frame)
        times.append(time.perf_counter() - start)

        annotated = draw_selected_landmarks(
        frame,
        keypoints,
        confidence_threshold=0.25
    )

    output_path = f"debug_{name.lower()}.jpg"
    cv2.imwrite(output_path, annotated)

    print(f"Saved {output_path}")

    average_ms = sum(times) / len(times) * 1000

    print(f"\nAverage inference: {average_ms:.1f} ms")

    for landmark, index in LANDMARKS.items():
        x, y, confidence = keypoints[index]

        print(
            f"{landmark:16s} "
            f"x={x:7.1f} "
            f"y={y:7.1f} "
            f"confidence={confidence:.3f}"
        )

    del detector
    gc.collect()

print("\nComparison complete.")