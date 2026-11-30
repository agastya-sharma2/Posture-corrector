
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QPushButton,
    QProgressBar,
    QVBoxLayout,
)


class CalibrationView(QFrame):
    """Displays calibration instructions and collection progress."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setObjectName("calibrationView")

        self.title_label = QLabel("PERSONAL CALIBRATION")
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setStyleSheet(
            "font-size: 25px; font-weight: bold;"
        )

        self.instruction_label = QLabel(
            "Sit in your normal, comfortable working posture.\n"
            "Look straight ahead and remain relaxed."
        )
        self.instruction_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.instruction_label.setWordWrap(True)
        self.instruction_label.setStyleSheet(
            "font-size: 17px; color: #A0A7B2;"
        )

        self.progress_label = QLabel("Preparing calibration...")
        self.progress_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.progress_label.setStyleSheet(
            "font-size: 30px; font-weight: bold; color: #63C78A;"
        )

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 10)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(18)

        self.cancel_button = QPushButton("CANCEL")
        self.cancel_button.setMinimumHeight(65)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 30, 30, 30)
        layout.setSpacing(24)

        layout.addStretch()
        layout.addWidget(self.title_label)
        layout.addWidget(self.instruction_label)
        layout.addWidget(self.progress_label)
        layout.addWidget(self.progress_bar)
        layout.addStretch()
        layout.addWidget(self.cancel_button)

    def update_countdown(self, seconds):
        """Display the countdown before sample collection."""

        if seconds > 0:
            self.progress_label.setText(
                f"Get into position!\n{seconds}"
            )
        else:
            self.progress_label.setText("Collecting samples...")

    def update_progress(self, current, total):
        """Update the sample counter and progress bar."""

        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(current)

        self.progress_label.setText(
            f"{current} / {total} samples"
        )

    def reset(self):
        """Reset the calibration display."""

        self.progress_bar.setValue(0)
        self.progress_label.setText("Preparing calibration...")
