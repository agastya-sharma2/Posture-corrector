# Posture Corrector

A computer-vision and machine-learning project exploring real-time posture monitoring.

Posture Corrector began as a Python application using OpenCV and MediaPipe to detect sitting posture. It has since evolved into a Raspberry Pi-based system using MoveNet and a custom-trained machine-learning classifier.

## Current Version

### v3 — Raspberry Pi Posture Monitor

The latest version runs on a Raspberry Pi with a camera and touchscreen display.

**Features:**
- Real-time upper-body pose estimation using MoveNet Thunder.
- Machine-learning posture classification.
- Three posture categories: neutral, forward head, and slouched.
- Personalized posture calibration.
- Fullscreen touchscreen interface.
- Temporal prediction smoothing.

**Hardware:**
- Raspberry Pi 4 (4 GB RAM)
- Raspberry Pi Camera Module 3
- Raspberry Pi 5-inch touchscreen

For installation instructions, technical details, model evaluation, and testing information, see the **[v3 documentation](v3/README.md)**.

## Previous Versions

The original implementations are preserved in the `legacy/` directory.

| Version | Description | Technology |
|---|---|---|
| v1 | Side-view posture detection | Python, OpenCV, MediaPipe |
| v2 | Live posture monitoring using a phone camera | Python, OpenCV, MediaPipe, DroidCam |
| v3 | Raspberry Pi-based real-time posture monitoring | Python, MoveNet, OpenCV, scikit-learn |

These versions document the development and evolution of the project.

## Repository Structure

```text
Posture-corrector-pi/
├── legacy/
│   ├── PostureCorrector_v1.py
│   ├── PostureCorrector_v2.py
│   ├── ClickError.wav
│   └── requirements.txt
│
├── v3/
│   ├── camera/
│   ├── data/
│   ├── ml/
│   ├── models/
│   ├── posture/
│   ├── scripts/
│   ├── tests/
│   ├── ui/
│   ├── vision/
│   ├── main.py
│   ├── collect_data.py
│   ├── requirements.txt
│   └── README.md
│
├── LICENSE
└── README.md
```

## Project Goals

The goal of this project is to explore how affordable hardware, computer vision, and machine learning can be combined to create an accessible posture-awareness tool.

This is an educational project, not a medical diagnostic or treatment device.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.