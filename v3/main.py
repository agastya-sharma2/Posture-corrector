
import time

from posture.inference import PostureInference


REPORT_INTERVAL = 1.0


def print_header():
    print("\n" + "=" * 48)
    print("             POSTURE CORRECTOR")
    print("=" * 48)


def print_calibration(calibration):
    print("\nCALIBRATION REFERENCES")
    print("-" * 48)
    print(f"  Neck angle:  {calibration.neck_reference:8.2f}°")
    print(f"  Arm angle:   {calibration.arm_reference:8.2f}°")
    print(f"  Head angle:  {calibration.head_reference:8.2f}°")
    print("-" * 48)


def print_prediction(result, fps, processing_time, invalid_count):
    prediction = result["prediction"]

    print("\n" + "=" * 48)
    print("                 LIVE POSTURE")
    print("=" * 48)

    print(f"\n  POSTURE:       {prediction.label.upper()}")
    print(f"  CONFIDENCE:    {prediction.confidence * 100:.1f}%")

    print("\n  CLASS PROBABILITIES")
    print("  " + "-" * 36)

    for label, probability in prediction.probabilities.items():
        percentage = probability * 100
        bar_length = round(percentage / 5)
        bar = "#" * bar_length

        print(f"  {label:16s} {percentage:5.1f}%  {bar}")

    print("\n  PERFORMANCE")
    print("  " + "-" * 36)
    print(f"  FPS:                 {fps:.1f}")
    print(f"  Processing time:     {processing_time:.1f} ms")

    if invalid_count:
        print(f"  Invalid frames:      {invalid_count}")

    print("\n" + "=" * 48)


def print_invalid_status(reason, fps, processing_time, invalid_count):
    print("\n" + "=" * 48)
    print("             POSTURE UNAVAILABLE")
    print("=" * 48)

    print(f"\n  Reason: {reason}")
    print(f"  FPS: {fps:.1f}")
    print(f"  Processing time: {processing_time:.1f} ms")
    print(f"  Invalid frames: {invalid_count}")

    print("\n  Waiting for a valid frame...")
    print("=" * 48)



def main():
    print_header()
    print("\nInitializing posture detection...")
    print("Press Ctrl+C to stop.\n")

    try:
        with PostureInference() as inference:

            if not inference.load_calibration():
                print("\nNo valid calibration profile found.")
                print("Please sit in your normal, comfortable working posture.")
                print("Collecting calibration samples...\n")

                def show_progress(current, total):
                    print(f"\rCalibration progress: {current}/{total}", end="", flush=True)

                inference.calibrate(progress_callback=show_progress)
                print("\nCalibration complete.")

            print("\nInference engine ready.")
            print_calibration(inference.calibration)

            print("\nStarting live posture monitoring...")

            report_start = time.perf_counter()
            frame_count = 0
            invalid_count = 0

            latest_result = None
            latest_processing_time = 0.0

            while True:
                frame_start = time.perf_counter()

                result = inference.process_frame()

                frame_end = time.perf_counter()

                latest_processing_time = (
                    frame_end - frame_start
                ) * 1000

                frame_count += 1
                latest_result = result

                if not result["is_valid"]:
                    invalid_count += 1

                elapsed = frame_end - report_start

                if elapsed >= REPORT_INTERVAL:
                    fps = frame_count / elapsed

                    if latest_result["is_valid"]:
                        print_prediction(
                            latest_result,
                            fps,
                            latest_processing_time,
                            invalid_count,
                        )
                    else:
                        print_invalid_status(
                            latest_result["reason"],
                            fps,
                            latest_processing_time,
                            invalid_count,
                        )

                    report_start = frame_end
                    frame_count = 0
                    invalid_count = 0

    except KeyboardInterrupt:
        print("\n\nStopping posture monitoring...")

    finally:
        print("Posture Corrector stopped.\n")


if __name__ == "__main__":
    main()

