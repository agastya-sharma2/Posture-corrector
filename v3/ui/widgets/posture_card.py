
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QVBoxLayout,
    QHBoxLayout,
)


class PostureCard(QFrame):
    """Displays the current posture classification and confidence."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setObjectName("postureCard")

        self.title_label = QLabel("POSTURE STATUS")
        self.title_label.setObjectName("sectionTitle")

        self.status_label = QLabel("Waiting for detection...")
        self.status_label.setObjectName("postureStatus")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.confidence_label = QLabel("Confidence: --")
        self.confidence_label.setObjectName("confidenceLabel")
        self.confidence_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        layout.addWidget(self.title_label)
        layout.addWidget(self.status_label)
        layout.addWidget(self.confidence_label)

    def update_result(self, result):
        """Update the card using a PostureInference result."""

        if not result.get("is_valid", False):
            self.status_label.setText("NOT DETECTED")
            self.status_label.setStyleSheet("color: #A0A7B2;")
            self.confidence_label.setText(
                result.get("reason") or "Waiting for a valid pose"
            )
            return

        prediction = result.get("prediction")

        if prediction is None:
            self.status_label.setText("NOT DETECTED")
            self.status_label.setStyleSheet("color: #A0A7B2;")
            self.confidence_label.setText("No prediction available")
            return

        label = prediction.label

        self.status_label.setText(label.replace("_", " ").upper())

        if label == "neutral":
            self.status_label.setStyleSheet("color: #63C78A;")
        elif label in ("slouched", "forward_head"):
            self.status_label.setStyleSheet("color: #E47777;")
        else:
            self.status_label.setStyleSheet("color: #A0A7B2;")

        confidence = prediction.confidence * 100

        self.confidence_label.setText(
            f"Confidence: {confidence:.1f}%"
        )