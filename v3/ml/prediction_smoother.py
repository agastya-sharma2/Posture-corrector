from collections import deque

from ml.classifier import PosturePrediction


class PredictionSmoother:

    def __init__(self, window_size=5):
        if window_size < 1:
            raise ValueError("Window size must be at least 1.")

        self.window_size = window_size
        self.history = deque(maxlen=window_size)

    def update(self, prediction: PosturePrediction) -> PosturePrediction:
        self.history.append(prediction.probabilities)

        averaged_probabilities = {
            label: sum(
                frame[label] for frame in self.history
            ) / len(self.history)
            for label in prediction.probabilities
        }

        predicted_label = max(
            averaged_probabilities,
            key=averaged_probabilities.get
        )

        return PosturePrediction(
            label=predicted_label,
            probabilities=averaged_probabilities,
        )

    def reset(self):
        self.history.clear()
