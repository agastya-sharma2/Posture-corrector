import pytest

from ml.classifier import PosturePrediction
from ml.prediction_smoother import PredictionSmoother


def make_prediction(label, neutral, forward_head, slouched):
    return PosturePrediction(
        label=label,
        probabilities={
            "neutral": neutral,
            "forward_head": forward_head,
            "slouched": slouched,
        },
    )


def test_smoother_returns_prediction():
    smoother = PredictionSmoother()

    prediction = make_prediction(
        "neutral", 0.8, 0.1, 0.1
    )

    result = smoother.update(prediction)

    assert result.label == "neutral"


def test_smoother_averages_probabilities():
    smoother = PredictionSmoother()

    smoother.update(
        make_prediction("neutral", 0.8, 0.1, 0.1)
    )

    result = smoother.update(
        make_prediction("neutral", 0.6, 0.2, 0.2)
    )

    assert result.probabilities["neutral"] == pytest.approx(0.7)
    assert result.probabilities["forward_head"] == pytest.approx(0.15)
    assert result.probabilities["slouched"] == pytest.approx(0.15)


def test_smoother_reduces_single_frame_switch():
    smoother = PredictionSmoother(window_size=5)

    for _ in range(4):
        result = smoother.update(
            make_prediction("neutral", 0.9, 0.05, 0.05)
        )

    result = smoother.update(
        make_prediction("forward_head", 0.05, 0.9, 0.05)
    )

    assert result.label == "neutral"


def test_smoother_eventually_changes_prediction():
    smoother = PredictionSmoother(window_size=5)

    for _ in range(4):
        smoother.update(
            make_prediction("neutral", 0.9, 0.05, 0.05)
        )

    for _ in range(5):
        result = smoother.update(
            make_prediction("forward_head", 0.05, 0.9, 0.05)
        )

    assert result.label == "forward_head"


def test_history_does_not_exceed_window_size():
    smoother = PredictionSmoother(window_size=3)

    for _ in range(5):
        smoother.update(
            make_prediction("neutral", 0.9, 0.05, 0.05)
        )

    assert len(smoother.history) == 3


def test_reset_clears_history():
    smoother = PredictionSmoother()

    smoother.update(
        make_prediction("neutral", 0.9, 0.05, 0.05)
    )

    smoother.reset()

    assert len(smoother.history) == 0


def test_invalid_window_size():
    with pytest.raises(ValueError):
        PredictionSmoother(window_size=0)
