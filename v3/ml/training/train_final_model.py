
import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from .common import (
    PROJECT_ROOT,
    GEOMETRY_FEATURE_COLUMNS,
    POSTURE_ORDER,
    load_training_data,
    create_model,
)


MODEL_PATH = PROJECT_ROOT / "models" / "posture_classifier_v1.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "posture_classifier_v1_metadata.json"


def main():
    print("\nFINAL MODEL TRAINING")
    print("=" * 60)

    # Load the cleaned dataset.
    X, y, subjects, sessions = load_training_data()

    # Use only the six selected geometry features.
    X = X[GEOMETRY_FEATURE_COLUMNS].copy()

    # Verify that the dataset contains all expected posture classes.
    if set(y.unique()) != set(POSTURE_ORDER):
        raise ValueError(
            f"Unexpected posture classes: {sorted(y.unique())}"
        )

    print("\nFINAL MODEL CONFIGURATION")
    print("=" * 60)
    print(f"Features: {len(GEOMETRY_FEATURE_COLUMNS)}")
    print(f"Training observations: {len(X)}")
    print(f"Participants: {subjects.nunique()}")
    print(f"Sessions: {sessions.nunique()}")
    print(f"Classes: {POSTURE_ORDER}")

    # Create and train the final Random Forest.
    model = create_model()
    model.fit(X, y)

    # Save the trained model.
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    # Save metadata describing the model.
    metadata = {
        "model_version": "1.0",
        "model_type": "RandomForestClassifier",
        "trained_at": datetime.now().astimezone().isoformat(),
        "dataset": "posture_dataset_v1.csv",
        "training_observations": len(X),
        "number_of_subjects": int(subjects.nunique()),
        "number_of_sessions": int(sessions.nunique()),
        "feature_columns": GEOMETRY_FEATURE_COLUMNS,
        "class_labels": POSTURE_ORDER,
        "model_parameters": {
            "n_estimators": 200,
            "random_state": 42,
            "class_weight": "balanced",
        },
        "software_versions": {
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
    }

    with open(METADATA_PATH, "w") as file:
        json.dump(metadata, file, indent=4)

    print("\nFEATURE IMPORTANCE")
    print("=" * 60)

    importances = pd.Series(
        model.feature_importances_,
        index=GEOMETRY_FEATURE_COLUMNS,
    ).sort_values(ascending=False)

    print(importances.to_string())

    print("\nMODEL SAVED")
    print("=" * 60)
    print(f"Classifier: {MODEL_PATH}")
    print(f"Metadata:   {METADATA_PATH}")
    print("\nFinal model training complete!")


if __name__ == "__main__":
    main()
