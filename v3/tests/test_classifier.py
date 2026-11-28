
import pytest

from ml.classifier import PostureClassifier


@pytest.fixture(scope="module")
def classifier():
    return PostureClassifier()


@pytest.fixture
def valid_features():
    return {
        "neck_angle": 45.0,
        "arm_angle": 90.0,
        "head_angle": 10.0,
        "neck_deviation": 5.0,
        "arm_deviation": 8.0,
        "head_deviation": 3.0,
    }


def test_classifier_loads_model(classifier):
    assert classifier.model is not None
    assert len(classifier.feature_columns) == 6
    assert len(classifier.class_labels) == 3


def test_prediction_returns_valid_result(classifier, valid_features):
    prediction = classifier.predict(valid_features)

    assert prediction.label in classifier.class_labels
    assert set(prediction.probabilities) == set(classifier.class_labels)


def test_probabilities_are_valid(classifier, valid_features):
    prediction = classifier.predict(valid_features)

    assert sum(prediction.probabilities.values()) == pytest.approx(1.0)

    for probability in prediction.probabilities.values():
        assert 0.0 <= probability <= 1.0


def test_confidence_matches_predicted_class(classifier, valid_features):
    prediction = classifier.predict(valid_features)

    assert prediction.confidence == prediction.probabilities[prediction.label]


def test_missing_feature_is_rejected(classifier, valid_features):
    del valid_features["neck_angle"]

    with pytest.raises(ValueError, match="Missing required feature"):
        classifier.predict(valid_features)


@pytest.mark.parametrize(
    "invalid_value",
    [None, float("nan"), float("inf"), True, "invalid"],
)
def test_invalid_feature_values_are_rejected(
    classifier,
    valid_features,
    invalid_value,
):
    valid_features["neck_angle"] = invalid_value

    with pytest.raises(ValueError, match="Invalid value"):
        classifier.predict(valid_features)
