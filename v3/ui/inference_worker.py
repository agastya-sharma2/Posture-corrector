
from threading import Event

from PySide6.QtCore import QObject, Signal, Slot

from posture.inference import PostureInference, CalibrationCancelled


class InferenceWorker(QObject):
    """Runs posture inference in a background thread."""

    result_ready = Signal(dict)
    status_changed = Signal(str)
    calibration_progress = Signal(int, int)
    calibration_countdown = Signal(int)
    error_occurred = Signal(str)
    finished = Signal()

    def __init__(self, force_calibration=False):
        super().__init__()

        self._stop_event = Event()
        self.inference = None
        self.force_calibration = force_calibration

    @Slot()
    def run(self):
        """Initialize inference, calibrate if necessary, and monitor posture."""

        try:
            self.status_changed.emit("Initializing camera and model...")

            self.inference = PostureInference()
            self.inference.start()

            if self._stop_event.is_set():
                return

            # Load an existing profile unless fresh calibration was requested.
            needs_calibration = (
                self.force_calibration
                or not self.inference.load_calibration()
            )

            if needs_calibration:
                self.status_changed.emit("Calibration required")
                self.calibration_progress.emit(0, 10)

                # Give the user time to get into position.
                for seconds in range(10, 0, -1):
                    if self._stop_event.is_set():
                        return

                    self.calibration_countdown.emit(seconds)

                    if self._stop_event.wait(1):
                        return

                self.calibration_countdown.emit(0)

                self.inference.calibrate(
                    progress_callback=self.calibration_progress.emit,
                    cancel_callback=self._stop_event.is_set,
                )

            if self._stop_event.is_set():
                return

            self.status_changed.emit("Monitoring posture")

            while not self._stop_event.is_set():
                result = self.inference.process_frame()
                self.result_ready.emit(result)

        except CalibrationCancelled:
            self.status_changed.emit("Calibration cancelled")

        except Exception as error:
            self.error_occurred.emit(str(error))

        finally:
            if self.inference is not None:
                self.inference.stop()
                self.inference = None

            self.status_changed.emit("Stopped")
            self.finished.emit()

    def stop(self):
        """Request a graceful shutdown."""

        self._stop_event.set()
