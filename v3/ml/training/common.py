
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "datasets"
    / "posture_dataset_v1.csv"
)

FIGURES_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "figures"
)


# --------------------------------------------------
# FEATURES
# --------------------------------------------------

FEATURE_COLUMNS = [
    "neck_angle",
    "arm_angle",
    "head_angle",
    "nose_confidence",
    "right_eye_confidence",
    "right_ear_confidence",
    "right_shoulder_confidence",
    "right_elbow_confidence",
    "right_wrist_confidence",
    "neck_deviation",
    "arm_deviation",
    "head_deviation",
]

GEOMETRY_FEATURE_COLUMNS = [
    "neck_angle",
    "arm_angle",
    "head_angle",
    "neck_deviation",
    "arm_deviation",
    "head_deviation",
]

POSTURE_ORDER = [
    "neutral",
    "forward_head",
    "slouched",
]

TARGET_COLUMN = "posture_label"

EXCLUDED_SAMPLE_IDS = {
    "fec3579331764d6090919537ffc1fb98"
}


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

def load_training_data():
    df = pd.read_csv(DATASET_PATH)

    excluded_count = df["sample_id"].isin(
        EXCLUDED_SAMPLE_IDS
    ).sum()

    df = df[
        ~df["sample_id"].isin(EXCLUDED_SAMPLE_IDS)
    ].copy()

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    subjects = df["subject_id"].copy()
    sessions = df["session_id"].copy()

    print("\nTRAINING DATA PREPARATION")
    print("=" * 50)
    print(f"Total observations: {len(df)}")
    print(f"Excluded observations: {excluded_count}")
    print(f"Number of features: {len(FEATURE_COLUMNS)}")
    print(f"Number of subjects: {subjects.nunique()}")
    print(f"Number of sessions: {sessions.nunique()}")

    print("\nClass distribution:")
    print(y.value_counts())

    print("\nSubject distribution:")
    print(subjects.value_counts())

    return X, y, subjects, sessions


# --------------------------------------------------
# MODEL CREATION
# --------------------------------------------------

def create_model():
    return RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
