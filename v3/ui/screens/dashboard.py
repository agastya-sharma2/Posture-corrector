
from PySide6.QtCore import Qt, QThread
from PySide6.QtWidgets import (
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
)

from ui.inference_worker import InferenceWorker
from ui.widgets.camera_view import CameraView
from ui.widgets.posture_card import PostureCard


class Dashboard(QWidget):
    """Main posture monitoring dashboard."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.thread = None
        self.worker = None

        self._setup_ui()

    def _setup_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(12)

        # Header
        header_layout = QHBoxLayout()

        title = QLabel("POSTURE CORRECTOR")
        title.setStyleSheet("""
            font-size: 24px;
            font-weight: bold;
            letter-spacing: 2px;
        """)

        self.status_label = QLabel("● STOPPED")
        self.status_label.setStyleSheet(
            "color: #E6B566; font-weight: bold;"
        )

        header_layout.addWidget(title)
        header_layout.addStretch()
        header_layout.addWidget(self.status_label)

        main_layout.addLayout(header_layout)

        # Camera preview
        self.camera_view = CameraView()
        main_layout.addWidget(self.camera_view, stretch=55)

        # Posture status
        self.posture_card = PostureCard()
        main_layout.addWidget(self.posture_card, stretch=30)

        # Controls
        controls_layout = QHBoxLayout()

        self.start_button = QPushButton("START MONITORING")
        self.start_button.setMinimumHeight(75)
        self.start_button.clicked.connect(self.start_monitoring)

        self.stop_button = QPushButton("STOP")
        self.stop_button.setMinimumHeight(75)
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_monitoring)

        controls_layout.addWidget(self.start_button)
        controls_layout.addWidget(self.stop_button)

        main_layout.addLayout(controls_layout)

    def start_monitoring(self):
        """Start inference in a background thread."""

        if self.thread is not None:
            if self.thread.isRunning():
                return

        self.thread = QThread(self)
        self.worker = InferenceWorker()

        self.worker.moveToThread(self.thread)

        self.thread.started.connect(self.worker.run)

        self.worker.result_ready.connect(self.update_result)
        self.worker.status_changed.connect(self.update_status)
        self.worker.error_occurred.connect(self.show_error)

        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.finished.connect(self._on_thread_finished)

        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)

        self.status_label.setText("● STARTING")

        self.thread.start()

    def stop_monitoring(self):
        """Request inference shutdown."""

        if self.worker is not None:
            self.worker.stop()

        self.stop_button.setEnabled(False)
        self.status_label.setText("● STOPPING")

    def update_result(self, result):
        """Update the dashboard with a new inference result."""

        self.posture_card.update_result(result)

        frame = result.get("frame")

        if frame is not None:
            self.camera_view.set_frame(frame)

    def update_status(self, status):
        """Update the connection status."""

        self.status_label.setText(f"● {status.upper()}")

    def show_error(self, message):
        """Display an inference error."""

        self.status_label.setText("● ERROR")
        self.status_label.setStyleSheet(
            "color: #E47777; font-weight: bold;"
        )
        self.posture_card.status_label.setText("ERROR")
        self.posture_card.confidence_label.setText(message)

    def _on_thread_finished(self):
        """Restore controls after worker shutdown."""

        self.thread = None
        self.worker = None

        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)

        self.status_label.setText("● STOPPED")
        self.status_label.setStyleSheet(
            "color: #E6B566; font-weight: bold;"
        )

    def shutdown(self):
        """Request worker shutdown before the window closes."""

        if self.worker is not None:
            self.worker.stop()

        if self.thread is not None and self.thread.isRunning():
            self.thread.quit()
            self.thread.wait()
