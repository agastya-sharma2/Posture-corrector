# Posture Corrector v3

A Raspberry Pi-based posture monitoring system that uses computer vision and machine learning to identify sitting posture patterns in real time.

## Overview

Posture Corrector is an accessible posture-awareness project designed to help students and desk-based workers become more aware of their sitting posture.

The system uses a Raspberry Pi camera to capture the user's upper body, estimates body landmarks using Google's MoveNet Thunder pose-estimation model, and analyzes geometric features with a custom-trained Random Forest classifier.

The application provides a touchscreen interface for calibration and real-time posture monitoring.

The interface displays the user's current posture classification in real time. It does not actively notify or alert users when poor posture is detected.

## Features

- Real-time upper-body pose estimation.
- Three posture classifications:
  - Neutral
  - Forward head
  - Slouched
- Personalized calibration to establish an individual's baseline posture.
- Fullscreen touchscreen interface.
- Continuous visual posture feedback through the touchscreen interface.
- Passive monitoring; no audio alerts, notifications, or vibration.
- Temporal prediction smoothing to reduce unstable classifications.
- Local posture profile storage.
- Automated software tests.

## Hardware

The project was developed and tested using:

- Raspberry Pi 4 (4 GB RAM)
- Raspberry Pi Camera Module 3
- Raspberry Pi 5-inch touchscreen (720 × 1280 portrait)

The application runs in fullscreen kiosk mode using Qt's EGLFS platform integration.

## How It Works

The system consists of two main machine-learning components.

### 1. Pose Estimation — MoveNet Thunder

The project uses the pretrained MoveNet Thunder model to detect body landmarks from camera frames.

These landmarks provide the coordinates and confidence values needed to analyze upper-body posture.

MoveNet Lightning is also included in the repository as an alternative model, but Thunder is the active model used by the application.

### 2. Posture Classification — Random Forest

A custom Random Forest classifier analyzes geometric features extracted from the detected landmarks.

The final classifier uses six features:

| Feature          | Description                             |
| ---------------- | --------------------------------------- |
| `neck_angle`     | Neck-related angle                      |
| `arm_angle`      | Arm angle                               |
| `head_angle`     | Head angle                              |
| `neck_deviation` | Deviation from calibrated neck baseline |
| `arm_deviation`  | Deviation from calibrated arm baseline  |
| `head_deviation` | Deviation from calibrated head baseline |

The classifier predicts one of three posture categories:

- `neutral`
- `forward_head`
- `slouched`

The final model uses 200 decision trees and balanced class weights.

### 3. Calibration

Before monitoring, the system can collect posture samples to establish a personalized baseline.

The calibration process collects 10 valid samples, requiring at least 5 valid samples for successful completion.

The resulting calibration profile is saved locally and used to calculate deviations from the user's baseline.

### 4. Prediction Smoothing

A temporal smoothing component uses a five-prediction window to reduce rapid fluctuations in posture classifications.

## Dataset

The custom posture classifier was trained using a dataset collected for this project.

| Dataset characteristic         | Value |
| ------------------------------ | ----: |
| Total collected observations   |   509 |
| Observations used for training |   508 |
| Excluded observations          |     1 |
| Participants                   |     3 |
| Recording sessions             |     9 |
| Input features in final model  |     6 |
| Posture classes                |     3 |

One observation was explicitly excluded during preprocessing using its sample ID.

### Class Distribution

| Posture class               | Observations |
| --------------------------- | -----------: |
| Neutral                     |          170 |
| Forward head                |          169 |
| Slouched                    |          169 |
| **Total used for training** |      **508** |

The dataset contains no missing values or duplicate sample IDs.

The three posture classes are approximately balanced.

## Model Evaluation

The classifier was evaluated using Leave-One-Subject-Out (LOSO) cross-validation.

In each evaluation round, data from one participant was held out for testing while data from the other two participants was used for training.

Two feature configurations were compared:

- All features: 12 input features, including landmark confidence measurements.
- Geometry only: 6 input features consisting of posture angles and calibration deviations.

### Results

| Held-out participant | All 12 features | Geometry only |
| -------------------- | --------------: | ------------: |
| Subject 001          |          96.49% |        96.49% |
| Subject 002          |          98.20% |        96.41% |
| Subject 003          |         100.00% |       100.00% |
| **Average accuracy** |      **98.23%** |    **97.63%** |

The geometry-only model was selected for the final implementation.

Although the full-feature model achieved slightly higher average accuracy, the geometry-only model performed comparably while using half as many input features.

### Evaluation Limitations

These results are preliminary.

The evaluation involved only three participants and nine recording sessions. High cross-validation accuracy on this dataset does not guarantee equivalent performance on unfamiliar users or in different environments.

Additional testing with a larger and more diverse group of participants is necessary to assess generalization.

Cross-validation accuracy should not be interpreted as guaranteed real-world accuracy.

## Project Structure

```text
v3/
├── camera/                 # Camera management
├── data/
│   ├── datasets/           # Training dataset
│   ├── processed/          # Evaluation outputs
│   └── profiles/           # Local calibration profiles
├── ml/
│   └── training/           # Model training and evaluation
├── models/                 # MoveNet and classifier models
├── posture/                # Posture analysis and calibration
├── scripts/                # Launch and utility scripts
├── tests/                  # Automated tests
├── ui/                     # Touchscreen interface
├── vision/                 # MoveNet and landmark processing
├── collect_data.py         # Dataset collection
├── main.py                 # Application entry point
├── requirements.txt        # Python dependencies
└── README.md
```

## Installation

### Requirements

- Raspberry Pi OS
- Python 3.13
- Raspberry Pi Camera Module supported by Picamera2
- Raspberry Pi touchscreen or compatible display

The verified development environment uses Raspberry Pi OS system packages alongside a Python virtual environment.

### 1. Install system dependencies

Install the Raspberry Pi-specific packages:

```bash
sudo apt update
sudo apt install python3-venv python3-picamera2 python3-pyside6
```

### 2. Clone the repository

```bash
git clone https://github.com/agastya-sharma2/Posture-corrector.git
cd Posture-corrector/v3
```

### 3. Create a virtual environment

The virtual environment must have access to system-installed packages such as Picamera2 and PySide6.

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
```

If you choose a different virtual environment location, use that location in the activation command.

### 4. Install Python dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Launch the application

From the `v3` directory:

```bash
chmod +x scripts/launch_ui.sh
./scripts/launch_ui.sh
```

The launcher configures Qt for fullscreen EGLFS operation, rotates the display, adjusts touchscreen coordinates, and starts the application.

**Note:** The launcher is designed for the Raspberry Pi display configuration used during development. Other display configurations may require adjustments.

## Running Tests

Activate the virtual environment, navigate to the `v3` directory, and run:

```bash
pytest -q
```

The development test suite contains 136 tests, all of which passed in the verified development environment.

These tests verify software behavior and do not measure posture-classification accuracy.

## Model Training and Evaluation

The training scripts are located in `ml/training/`.

Train the final classifier:

```bash
python -m ml.training.train_final_model
```

Run subject-independent evaluation:

```bash
python -m ml.training.train_subject_split
```

Compare the available feature configurations using the evaluation outputs and confusion matrices saved under `data/processed/figures/`.

## Limitations and Future Improvements

Current limitations include:

- A relatively small dataset containing only three participants.
- Limited evidence of generalization to unfamiliar users.
- Dependence on camera positioning, lighting, and landmark detection quality.
- Posture categories simplify a continuous and individual phenomenon.

Potential future improvements include:

- Collecting more samples from a larger and more diverse participant group.
- Conducting additional subject-independent evaluations.
- Improving robustness to camera placement and environmental changes.
- Expanding posture analysis and feedback options.
- Introducing an alert system when bad posture is detected.

## Project Goal

Posture Corrector aims to explore how affordable hardware, computer vision, and machine learning can be combined to create an accessible posture-awareness tool.

It is an educational and awareness-oriented project, not a medical diagnostic or treatment device.

## License

This project is licensed under the MIT License.
See the [LICENSE](../LICENSE) file for details.
