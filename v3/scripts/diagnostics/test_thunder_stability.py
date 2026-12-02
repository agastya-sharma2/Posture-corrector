
import cv2
import time
import subprocess
import numpy as np
import psutil

from camera.camera_manager import CameraManager
from vision.movenet import MoveNet
from vision.visualization import draw_selected_landmarks


MODEL_PATH = "models/movenet_thunder.tflite"

DURATION_SECONDS = 5
CONFIDENCE_THRESHOLD = 0.25
THERMAL_SAMPLE_INTERVAL = 5

LANDMARKS = {
    "shoulder": 6,
    "elbow": 8,
    "wrist": 10,
}

THROTTLE_FLAGS = {
    0: "Under-voltage",
    1: "Frequency capped",
    2: "Currently throttled",
    3: "Soft temperature limit",
}

HISTORICAL_FLAGS = {
    16: "Under-voltage occurred",
    17: "Frequency capping occurred",
    18: "Throttling occurred",
    19: "Soft temperature limit occurred",
}


def run_vcgencmd(command):
    try:
        result = subprocess.run(
            ["vcgencmd", command],
            capture_output=True,
            text=True,
            timeout=2
        )

        if result.returncode == 0:
            return result.stdout.strip()

    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    return None


def read_temperature():
    result = run_vcgencmd("measure_temp")

    if result is None:
        return None

    try:
        return float(result.split("=")[1].split("'")[0])
    except (IndexError, ValueError):
        return None


def read_throttle_status():
    result = run_vcgencmd("get_throttled")

    if result is None:
        return None, None

    try:
        value = int(result.split("=")[1], 16)

        current = [
            description
            for bit, description in THROTTLE_FLAGS.items()
            if value & (1 << bit)
        ]

        historical = [
            description
            for bit, description in HISTORICAL_FLAGS.items()
            if value & (1 << bit)
        ]

        return current, historical

    except (IndexError, ValueError):
        return None, None


def report_landmark(name, values):
    values = np.array(values)

    failures = np.sum(values < CONFIDENCE_THRESHOLD)

    print(f"\n{name.upper()}")
    print("-" * 40)
    print(f"Average confidence : {np.mean(values):.3f}")
    print(f"Median confidence  : {np.median(values):.3f}")
    print(f"Minimum confidence : {np.min(values):.3f}")
    print(f"Maximum confidence : {np.max(values):.3f}")
    print(f"Failed frames      : {failures}/{len(values)}")
    print(f"Failure percentage: {failures / len(values) * 100:.1f}%")


def main():
    print("Loading MoveNet Thunder...")

    detector = MoveNet(
        model_path=MODEL_PATH,
        num_threads=2
    )

    process = psutil.Process()

    confidence_data = {
        name: [] for name in LANDMARKS
    }

    inference_times = []
    capture_times = []
    loop_times = []

    process_cpu = []
    system_cpu = []

    temperatures = []
    throttle_samples = []

    last_frame = None
    last_landmarks = None

    print("\nStarting camera...")

    with CameraManager() as camera:

        print("\nKeep your normal working posture.")
        print("Both arms should be in their usual keyboard positions.")
        print(f"Testing for {DURATION_SECONDS} seconds.\n")

        # Warm-up
        warmup_frame = camera.capture_frame()
        detector.detect(warmup_frame)

        # Initialize CPU measurements
        process.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None)

        start_time = time.perf_counter()
        last_thermal_sample = start_time - THERMAL_SAMPLE_INTERVAL

        frame_count = 0

        while time.perf_counter() - start_time < DURATION_SECONDS:

            loop_start = time.perf_counter()

            # Camera capture
            capture_start = time.perf_counter()
            frame = camera.capture_frame()
            capture_ms = (
                time.perf_counter() - capture_start
            ) * 1000

            # Pose estimation
            inference_start = time.perf_counter()
            landmarks = detector.detect(frame)
            inference_ms = (
                time.perf_counter() - inference_start
            ) * 1000

            loop_ms = (
                time.perf_counter() - loop_start
            ) * 1000

            # Landmark confidence
            for name, index in LANDMARKS.items():
                confidence_data[name].append(
                    float(landmarks[index, 2])
                )

            # Performance measurements
            inference_times.append(inference_ms)
            capture_times.append(capture_ms)
            loop_times.append(loop_ms)

            process_cpu.append(
                process.cpu_percent(interval=None)
            )

            system_cpu.append(
                psutil.cpu_percent(interval=None)
            )

            frame_count += 1

            last_frame = frame
            last_landmarks = landmarks

            elapsed = time.perf_counter() - start_time

            # Temperature and throttling every 5 seconds
            if elapsed >= 0 and (
                time.perf_counter() - last_thermal_sample
                >= THERMAL_SAMPLE_INTERVAL
            ):
                temperature = read_temperature()
                current, historical = read_throttle_status()

                if temperature is not None:
                    temperatures.append(temperature)

                if current is not None:
                    throttle_samples.append(
                        (current, historical)
                    )

                last_thermal_sample = time.perf_counter()

                wrist_values = confidence_data["wrist"]
                wrist_failures = sum(
                    value < CONFIDENCE_THRESHOLD
                    for value in wrist_values
                )

                temp_text = (
                    f"{temperature:.1f} C"
                    if temperature is not None
                    else "unavailable"
                )

                print(
                    f"{elapsed:5.1f}s | "
                    f"Frames: {frame_count:3d} | "
                    f"Wrist failures: {wrist_failures:3d} | "
                    f"Temperature: {temp_text}"
                )

    # Save a representative final frame
    if last_frame is not None:
        annotated = draw_selected_landmarks(
            last_frame,
            last_landmarks,
            confidence_threshold=CONFIDENCE_THRESHOLD
        )

        cv2.imwrite(
            "debug_thunder_stability.jpg",
            annotated
        )

    # Final report
    print("\n" + "=" * 55)
    print("THUNDER STABILITY TEST RESULTS")
    print("=" * 55)

    actual_duration = time.perf_counter() - start_time

    print(f"\nTest duration: {actual_duration:.1f} seconds")
    print(f"Total frames: {frame_count}")
    print(f"Average processing rate: {frame_count / actual_duration:.2f} FPS")

    print("\nLANDMARK DETECTION")
    print("=" * 55)

    for name, values in confidence_data.items():
        report_landmark(name, values)

    print("\nPROCESSING PERFORMANCE")
    print("=" * 55)

    print(f"Average inference: {np.mean(inference_times):.2f} ms")
    print(f"Inference p95: {np.percentile(inference_times, 95):.2f} ms")
    print(f"Maximum inference: {np.max(inference_times):.2f} ms")

    print(f"Average camera capture: {np.mean(capture_times):.2f} ms")
    print(f"Average loop time: {np.mean(loop_times):.2f} ms")

    print(f"Average process CPU: {np.mean(process_cpu):.1f}%")
    print(f"Peak process CPU: {np.max(process_cpu):.1f}%")

    print(f"Average system CPU: {np.mean(system_cpu):.1f}%")
    print(f"Peak system CPU: {np.max(system_cpu):.1f}%")

    print("\nTHERMAL PERFORMANCE")
    print("=" * 55)

    if temperatures:
        print(f"Starting temperature: {temperatures[0]:.1f} C")
        print(f"Average temperature: {np.mean(temperatures):.1f} C")
        print(f"Maximum temperature: {np.max(temperatures):.1f} C")
        print(f"Final temperature: {temperatures[-1]:.1f} C")
    else:
        print("Temperature readings unavailable.")

    print("\nTHROTTLING STATUS")
    print("=" * 55)

    if throttle_samples:
        current_flags = [
            item[0] for item in throttle_samples
        ]

        historical_flags = [
            item[1] for item in throttle_samples
        ]

        active = [
            flag for flags in current_flags for flag in flags
        ]

        historical = [
            flag for flags in historical_flags for flag in flags
        ]

        if active:
            print("Active throttling/voltage flags:")
            for flag in sorted(set(active)):
                print(f"  - {flag}")
        else:
            print("No active throttling or voltage flags observed.")

        if historical:
            print("\nHistorical flags (may predate this test):")
            for flag in sorted(set(historical)):
                print(f"  - {flag}")
        else:
            print("\nNo historical flags reported.")

        print(
            f"\nThermal samples collected: {len(throttle_samples)}"
        )

    else:
        print("Throttling information unavailable.")

    print("\nSaved debug_thunder_stability.jpg")

    del detector


if __name__ == "__main__":
    main()
