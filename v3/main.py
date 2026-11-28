from posture.inference import PostureInference


def main():
    try:
        with PostureInference() as inference:

            calibration = inference.calibration

            print("\nCalibration references:")
            print(f"Neck: {calibration.neck_reference:.1f}")
            print(f"Arm:  {calibration.arm_reference:.1f}")
            print(f"Head: {calibration.head_reference:.1f}")

            print("\nStarting posture analysis. Press Ctrl+C to quit.\n")

            while True:
                result = inference.process_frame()

                if result["is_valid"]:
                    prediction = result["prediction"]

                    print("\n" + "=" * 40)
                    print(f"POSTURE: {prediction.label.upper()}")
                    print(
                        f"Confidence: "
                        f"{prediction.confidence * 100:.1f}%"
                    )

                    print("\nClass probabilities:")

                    for label, probability in prediction.probabilities.items():
                        print(
                            f"{label:16s}: "
                            f"{probability * 100:5.1f}%"
                        )

                    print("=" * 40)

                else:
                    print(f"\nInvalid frame: {result['reason']}")

    except KeyboardInterrupt:
        print("\nPosture analysis stopped.")


if __name__ == "__main__":
    main()
