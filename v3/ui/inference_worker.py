
from threading import Event

from PySide6.QtCore import QObject, Signal, Slot

from posture.inference import PostureInference


class InferenceWorker(QObject):
    """Runs posture inference in a background thread."""

    result_ready = Signal(dict)
    status_changed = Signal(str)
    error_occurred = Signal(str)
    finished = Signal()

    def __init__(self):
        super().__init__()

        self._stop_event = Event()

        self.inference = None

    @Slot()
    def run(self):
        """Initialize inference and continuously process frames."""

        try:
            self.status_changed.emit("Initializing camera and model...")

            self.inference = PostureInference()
            self.inference.start()

            if self._stop_event.is_set():
                return

            self.status_changed.emit("Monitoring posture")

            while not self._stop_event.is_set():
                result = self.inference.process_frame()
                self.result_ready.emit(result)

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
