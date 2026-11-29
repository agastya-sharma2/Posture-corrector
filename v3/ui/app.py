
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QLabel,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
)

from ui.styles import GLOBAL_STYLE


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Posture Corrector")
        self._setup_ui()

    def _setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(32, 24, 32, 24)
        main_layout.setSpacing(20)

        header_layout = QHBoxLayout()

        title = QLabel("POSTURE CORRECTOR")
        title.setStyleSheet("""
            font-size: 24px;
            font-weight: bold;
            letter-spacing: 2px;
        """)

        self.status = QLabel("● DISPLAY TEST")
        self.status.setStyleSheet("""
            color: #E6B566;
            font-size: 13px;
            font-weight: bold;
        """)

        header_layout.addWidget(title)
        header_layout.addStretch()
        header_layout.addWidget(self.status)

        main_layout.addLayout(header_layout)

        content = QLabel(
            "Touch the button below to test the touchscreen."
        )
        content.setAlignment(Qt.AlignmentFlag.AlignCenter)
        content.setStyleSheet("""
            background-color: #22262E;
            border-radius: 16px;
            font-size: 22px;
            color: #A0A7B2;
        """)

        main_layout.addWidget(content, stretch=1)

        test_button = QPushButton("TEST TOUCHSCREEN")
        test_button.setMinimumHeight(90)
        test_button.clicked.connect(self.on_touch_test)

        main_layout.addWidget(test_button)

    def on_touch_test(self):
        self.status.setText("● TOUCHSCREEN WORKING")
        self.status.setStyleSheet("""
            color: #63C78A;
            font-size: 13px;
            font-weight: bold;
        """)


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(GLOBAL_STYLE)

    window = MainWindow()
    window.showFullScreen()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
