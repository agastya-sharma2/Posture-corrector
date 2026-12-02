
import cv2
import time
import gc
import numpy as np
import psutil

from camera.camera_manager import CameraManager
from vision.movenet import MoveNet
from vision.visualization import draw_selected_landmarks


MODEL_PATH = "models/movenet_thunder.tflite"
NUM_FRAMES = 20

detector = MoveNet(
    model_path=MODEL_PATH,
    num_threads=2
)

process = psutil.Process()

results = []
capture_times = []
inference_times = []
loop_times = []
process_cpu = []
system_cpu = []

with CameraManager() as camera:
    print("\nKeep your normal working posture.")
    print("Collecting 20 frames...\n")

    # Warm up the model.
    warmup_frame = camera.capture_frame()
    detector.detect(warmup_frame)

    # Prime CPU measurements.
    process.cpu_percent(interval=None)
    psutil.cpu_percent(interval=None)

    for i in range(NUM_FRAMES):
        loop_start = time.perf_counter()

        # Camera capture timing
        start = time.perf_counter()
        frame = camera.capture_frame()
        capture_ms = (time.perf_counter() - start) * 1000

        # MoveNet inference timing
        start = time.perf_counter()
        landmarks = detector.detect(frame)
        inference_ms = (time.perf_counter() - start) * 1000

        total_ms = (time.perf_counter() - loop_start) * 1000

        # CPU measurements since previous reading
        process_usage = process.cpu_percent(interval=None)
        system_usage = psutil.cpu_percent(interval=None)

        wrist_confidence = float(landmarks[10, 2])

        results.append((
            wrist_confidence,
            frame.copy(),
            landmarks.copy()
        ))

        capture_times.append(capture_ms)
        inference_times.append(inference_ms)
        loop_times.append(total_ms)
        process_cpu.append(process_usage)
        system_cpu.append(system_usage)

        print(
            f"Frame {i + 1:02d}: "
            f"wrist={wrist_confidence:.3f} | "
            f"inference={inference_ms:.1f} ms | "
            f"capture={capture_ms:.1f} ms | "
            f"process CPU={process_usage:.1f}% | "
            f"system CPU={system_usage:.1f}%"
        )

# Select frame closest to median wrist confidence.
results.sort(key=lambda item: item[0])
confidence, frame, landmarks = results[len(results) // 2]

annotated = draw_selected_landmarks(
    frame,
    landmarks,
    confidence_threshold=0.25
)

cv2.imwrite("debug_thunder_live.jpg", annotated)


def report(label, values):
    print(f"{label:28s}: {np.mean(values):.2f} average")


scores = [item[0] for item in results]

print("\n" + "=" * 48)
print("THUNDER PERFORMANCE REPORT")
print("=" * 48)

report("Inference time (ms)", inference_times)
report("Camera capture time (ms)", capture_times)
report("Total loop time (ms)", loop_times)

print(f"Inference p95 (ms)          : {np.percentile(inference_times, 95):.2f}")
print(f"Process CPU average (%)     : {np.mean(process_cpu):.1f}")
print(f"Process CPU peak (%)        : {np.max(process_cpu):.1f}")
print(f"System CPU average (%)      : {np.mean(system_cpu):.1f}")
print(f"System CPU peak (%)         : {np.max(system_cpu):.1f}")

print("\nWRIST DETECTION")
print("-" * 48)
print(f"Average confidence          : {np.mean(scores):.3f}")
print(f"Median confidence           : {np.median(scores):.3f}")
print(f"Minimum confidence          : {np.min(scores):.3f}")
print(f"Maximum confidence          : {np.max(scores):.3f}")
print(f"Frames above 0.25            : {sum(s >= 0.25 for s in scores)}/{NUM_FRAMES}")

print("\nSaved debug_thunder_live.jpg")

del detector
gc.collect()
