import pandas as pd
from pathlib import Path

import numpy as np


EXPECTED_LABELS = {
    "neutral",
    "forward_head",
    "slouched",
}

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

CONFIDENCE_COLUMNS = [
    column for column in FEATURE_COLUMNS
    if "confidence" in column
]

ANGLE_COLUMNS = [
    "neck_angle",
    "arm_angle",
    "head_angle",
]

DEVIATION_COLUMNS = [
    "neck_deviation",
    "arm_deviation",
    "head_deviation",
]

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "datasets"
    / "posture_dataset_v1.csv"
)


def load_dataset(path=DATASET_PATH):
    """
    Load the posture dataset from CSV.

    Returns a pandas DataFrame.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    dataframe = pd.read_csv(path)

    if dataframe.empty:
        raise ValueError("Dataset is empty.")

    print(f"Dataset loaded successfully: {path}")
    print(f"Total observations: {len(dataframe)}")

    return dataframe

def analyze_dataset_structure(df):
    """Display the dataset's structure and sample distribution."""

    print("\n" + "=" * 55)
    print("DATASET STRUCTURE")
    print("=" * 55)

    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    print("\nColumn names:")
    for column in df.columns:
        print(f"  - {column}")

    print("\nColumn data types:")
    print(df.dtypes)

    print("\n" + "=" * 55)
    print("SAMPLES PER POSTURE")
    print("=" * 55)

    print(df["posture_label"].value_counts().to_string())

    print("\n" + "=" * 55)
    print("SAMPLES PER SUBJECT")
    print("=" * 55)

    print(df["subject_id"].value_counts().to_string())

    print("\n" + "=" * 55)
    print("SUBJECT / POSTURE DISTRIBUTION")
    print("=" * 55)

    distribution = pd.crosstab(
        df["subject_id"],
        df["posture_label"]
    )

    print(distribution)

def check_data_quality(df):
    """Check the dataset for common data-quality problems."""

    print("\n" + "=" * 55)
    print("DATA QUALITY CHECKS")
    print("=" * 55)

    # Missing values
    missing_values = df.isna().sum().sum()
    print(f"\nMissing values: {missing_values}")

    # Duplicate sample IDs
    duplicate_ids = df["sample_id"].duplicated().sum()
    print(f"Duplicate sample IDs: {duplicate_ids}")

    # Unexpected posture labels
    unexpected_labels = (
        set(df["posture_label"].dropna())
        - EXPECTED_LABELS
    )
    print(f"Unexpected posture labels: {unexpected_labels}")

    # Non-finite feature values
    feature_data = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    invalid_numeric = (~np.isfinite(feature_data)).sum()
    print(f"Non-finite feature values: {invalid_numeric}")

    # Confidence scores must be between 0 and 1
    invalid_confidence = (
        ~df[CONFIDENCE_COLUMNS]
        .apply(lambda column: column.between(0, 1))
        .all(axis=1)
    ).sum()

    print(f"Invalid confidence rows: {invalid_confidence}")

    # Angles must be between 0 and 180 degrees
    invalid_angles = (
        ~df[ANGLE_COLUMNS]
        .apply(lambda column: column.between(0, 180))
        .all(axis=1)
    ).sum()

    print(f"Invalid angle rows: {invalid_angles}")

    # Calibration deviations cannot be negative
    invalid_deviations = (
        (df[DEVIATION_COLUMNS] < 0)
        .any(axis=1)
    ).sum()

    print(f"Negative deviation rows: {invalid_deviations}")

    # Timestamps must be parseable
    timestamps = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
        utc=True,
    )

    invalid_timestamps = timestamps.isna().sum()
    print(f"Invalid timestamps: {invalid_timestamps}")

    print("\nData quality checks complete.")

def calculate_descriptive_statistics(df):
    """Calculate feature statistics for each posture class."""

    print("\n" + "=" * 55)
    print("DESCRIPTIVE STATISTICS BY POSTURE")
    print("=" * 55)

    statistics = df.groupby("posture_label")[FEATURE_COLUMNS].agg(
        ["mean", "std", "min", "median", "max"]
    )

    print(statistics.round(3).to_string())

    print("\n" + "=" * 55)
    print("FEATURE STATISTICS BY SUBJECT")
    print("=" * 55)

    subject_statistics = df.groupby("subject_id")[
        FEATURE_COLUMNS
    ].mean()

    print(subject_statistics.round(3).to_string())

    return statistics


def compare_subject_postures(df):
    """Compare median posture deviations across subjects."""

    comparison = (
        df.groupby(
            ["subject_id", "posture_label"]
        )[
            [
                "neck_deviation",
                "arm_deviation",
                "head_deviation",
            ]
        ]
        .median()
        .round(2)
    )

    print("\n" + "=" * 65)
    print("MEDIAN POSTURE DEVIATIONS BY SUBJECT")
    print("=" * 65)

    print(comparison.to_string())

    print("\nSubject comparison complete.")



if __name__ == "__main__":
    df = load_dataset()

    analyze_dataset_structure(df)
    check_data_quality(df)
    calculate_descriptive_statistics(df)
    compare_subject_postures(df)

    outlier = df[
    (df["posture_label"] == "forward_head")
    & (df["arm_deviation"] > 40)
    ]

    print("\nUNUSUAL OBSERVATIONS")
    print(
        outlier[
            [
                "subject_id",
                "session_id",
                "timestamp",
                "arm_angle",
                "arm_deviation",
            ]
        ].to_string(index=False)
    )

    print("\nSESSIONS PER SUBJECT AND POSTURE")
    print("=" * 60)

    session_counts = (
        df.groupby(["subject_id", "posture_label"])["session_id"]
        .nunique()
        .unstack(fill_value=0)
    )

    print(session_counts)

    print("\nTOTAL UNIQUE SESSIONS PER SUBJECT")
    print("=" * 60)

    print(df.groupby("subject_id")["session_id"].nunique())

    print("\nSLOUCHED SESSION COMPARISON")
    print("=" * 70)

    slouched = df[df["posture_label"] == "slouched"]

    print(
        slouched.groupby(["subject_id", "session_id"])[
            [
                "neck_angle",
                "arm_angle",
                "head_angle",
                "neck_deviation",
                "arm_deviation",
                "head_deviation",
            ]
        ].median().round(2)
    )