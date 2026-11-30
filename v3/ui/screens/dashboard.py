
from PySide6.QtCore import Qt, QThread
from PySide6.QtWidgets import (
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QStackedWidget,
)

from ui.inference_worker import InferenceWorker
from ui.widgets.camera_view import CameraView
from ui.widgets.posture_card import PostureCard
from ui.widgets.calibration_view import CalibrationView


class Dashboard(QWidget):
    """Main posture monitoring dashboard."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.thread = None
        self.worker = None
        self._error_message = None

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

        # Stacked pages
        self.pages = QStackedWidget()

        # Calibration page
        self.calibration_view = CalibrationView()
        self.calibration_view.cancel_button.clicked.connect(
            self.stop_monitoring
        )

        self.pages.addWidget(self.calibration_view)

        # Monitoring page
        monitoring_page = QWidget()
        monitoring_layout = QVBoxLayout(monitoring_page)
        monitoring_layout.setContentsMargins(0, 0, 0, 0)
        monitoring_layout.setSpacing(12)

        self.camera_view = CameraView()
        monitoring_layout.addWidget(self.camera_view, stretch=55)

        self.posture_card = PostureCard()
        monitoring_layout.addWidget(self.posture_card, stretch=30)

        # Controls
        controls_layout = QHBoxLayout()

        self.start_button = QPushButton("START MONITORING")
        self.start_button.setMinimumHeight(75)
        self.start_button.clicked.connect(self.start_monitoring)

        self.calibrate_button = QPushButton("CALIBRATE")
        self.calibrate_button.setMinimumHeight(75)
        self.calibrate_button.clicked.connect(self.start_calibration)

        self.stop_button = QPushButton("STOP")
        self.stop_button.setMinimumHeight(75)
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_monitoring)

        controls_layout.addWidget(self.start_button)
        controls_layout.addWidget(self.calibrate_button)
        controls_layout.addWidget(self.stop_button)

        monitoring_layout.addLayout(controls_layout)

        self.pages.addWidget(monitoring_page)

        main_layout.addWidget(self.pages)

        # Show the monitoring dashboard when the application opens.
        self.pages.setCurrentIndex(1)

    def start_monitoring(self):
        """Start monitoring using the saved profile if available."""

        self._start_worker(force_calibration=False)

    def start_calibration(self):
        """Start a fresh calibration, replacing the saved profile."""

        self._start_worker(force_calibration=True)

    def _start_worker(self, force_calibration=False):
        """Start inference in a background thread."""

        if self.thread is not None:
            if self.thread.isRunning():
                return

        self._error_message = None
        self.calibration_view.reset()

        self.thread = QThread(self)
        self.worker = InferenceWorker(
            force_calibration=force_calibration
        )

        self.worker.moveToThread(self.thread)

        self.thread.started.connect(self.worker.run)

        self.worker.result_ready.connect(self.update_result)
        self.worker.status_changed.connect(self.update_status)

        self.worker.calibration_progress.connect(
            self.calibration_view.update_progress
        )

        self.worker.calibration_countdown.connect(
            self.calibration_view.update_countdown
        )

        self.worker.error_occurred.connect(self.show_error)

        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.finished.connect(self._on_thread_finished)

        self.start_button.setEnabled(False)
        self.calibrate_button.setEnabled(False)
        self.stop_button.setEnabled(True)

        self.pages.setCurrentIndex(1)

        self.status_label.setText("● STARTING")
        self.status_label.setStyleSheet(
            "color: #E6B566; font-weight: bold;"
        )

        self.thread.start()

    def stop_monitoring(self):
        """Request inference shutdown."""

        if self.worker is not None:
            self.worker.stop()

        self.stop_button.setEnabled(False)
        self.calibration_view.cancel_button.setEnabled(False)

        self.status_label.setText("● STOPPING")

    def update_result(self, result):
        """Update the dashboard with a new inference result."""

        self.posture_card.update_result(result)

        frame = result.get("frame")

        if frame is not None:
            self.camera_view.set_frame(frame)

    def update_status(self, status):
        """Switch pages and update the connection status."""

        if status == "Calibration required":
            self.pages.setCurrentIndex(0)

        elif status in ("Monitoring posture", "Calibration cancelled"):
            self.pages.setCurrentIndex(1)

        self.status_label.setText(f"● {status.upper()}")

        if status == "Monitoring posture":
            self.status_label.setStyleSheet(
                "color: #63C78A; font-weight: bold;"
            )

    def show_error(self, message):
        """Display an inference error."""

        self._error_message = message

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
        self.calibrate_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.calibration_view.cancel_button.setEnabled(True)

        if self._error_message:
            self.status_label.setText("● ERROR")
            self.status_label.setStyleSheet(
                "color: #E47777; font-weight: bold;"
            )
        else:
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
