
import sys

from PySide6.QtWidgets import QApplication, QMainWindow

from ui.screens.dashboard import Dashboard
from ui.styles import GLOBAL_STYLE


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Posture Corrector")

        self.dashboard = Dashboard()
        self.setCentralWidget(self.dashboard)

    def closeEvent(self, event):
        """Safely stop inference before closing the application."""

        self.dashboard.shutdown()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(GLOBAL_STYLE)

    window = MainWindow()
    window.showFullScreen()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
