BACKGROUND = "#171A20"
SURFACE = "#22262E"
SURFACE_LIGHT = "#2B303A"

TEXT_PRIMARY = "#F1F3F5"
TEXT_SECONDARY = "#A0A7B2"

ACCENT = "#8BC5A0"
SUCCESS = "#63C78A"
WARNING = "#E6B566"
DANGER = "#E47777"


GLOBAL_STYLE = f"""
QMainWindow {{
    background-color: {BACKGROUND};
}}

QWidget {{
    color: {TEXT_PRIMARY};
    font-family: "DejaVu Sans";
    font-size: 14px;
}}

QPushButton {{
    background-color: {SURFACE};
    color: {TEXT_PRIMARY};
    border: 1px solid {SURFACE_LIGHT};
    border-radius: 10px;
    padding: 12px 18px;
}}

QPushButton:hover {{
    background-color: {SURFACE_LIGHT};
}}

QPushButton:pressed {{
    background-color: {ACCENT};
    color: {BACKGROUND};
}}

QLabel {{
    background-color: transparent;
}}
"""