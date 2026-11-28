
import json
from dataclasses import dataclass
from pathlib import Path

import joblib

import math
from numbers import Real

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "models" / "posture_classifier_v1.joblib"
)

DEFAULT_METADATA_PATH = (
    PROJECT_ROOT / "models" / "posture_classifier_v1_metadata.json"
)


@dataclass(frozen=True)
class PosturePrediction:
    label: str
    probabilities: dict[str, float]

    @property
    def confidence(self) -> float:
        return self.probabilities[self.label]


class PostureClassifier:

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
    ):
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)

        # Load model metadata.
        with open(self.metadata_path, "r") as file:
            self.metadata = json.load(file)

        self.feature_columns = self.metadata["feature_columns"]
        self.class_labels = self.metadata["class_labels"]

        # Load the trained model.
        self.model = joblib.load(self.model_path)

        # Check that the model and metadata agree.
        model_features = list(self.model.feature_names_in_)
        model_classes = list(self.model.classes_)

        if model_features != self.feature_columns:
            raise ValueError(
                "Model feature names do not match metadata."
            )

        if set(model_classes) != set(self.class_labels):
            raise ValueError(
                "Model classes do not match metadata."
            )
    
    def predict(self, features: dict) -> PosturePrediction:
        # Verify that all required model features are present and valid.
        values = {}

        for name in self.feature_columns:
            if name not in features:
                raise ValueError(
                    f"Missing required feature: {name}"
                )

            value = features[name]

            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"Invalid value for feature '{name}': {value}"
                )

            values[name] = float(value)

        # Create a DataFrame with the exact training feature names and order.
        sample = pd.DataFrame(
            [[values[name] for name in self.feature_columns]],
            columns=self.feature_columns,
        )

        # Generate prediction and class probabilities.
        predicted_label = str(self.model.predict(sample)[0])
        raw_probabilities = self.model.predict_proba(sample)[0]

        probabilities = {
            str(label): float(probability)
            for label, probability in zip(
                self.model.classes_,
                raw_probabilities,
            )
        }

        return PosturePrediction(
            label=predicted_label,
            probabilities=probabilities,
        )
