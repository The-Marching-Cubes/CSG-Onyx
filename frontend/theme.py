"""Colors and the application style sheet (One Dark-like)."""

COLORS = {
    "window": "#282C34",
    "panel": "#21252B",
    "editor": "#1E2227",
    "border": "#3E4451",
    "text": "#ABB2BF",
    "muted": "#7F848E",
    "current_line": "#2C323C",
    "accent": "#528BFF",
    "warning": "#E5C07B",
}

STYLESHEET = """
QMainWindow, QDialog {{ background-color: {window}; color: {text}; }}

QMenuBar {{ background-color: {panel}; color: {text}; padding: 4px; }}
QMenuBar::item:selected {{ background-color: {border}; }}
QMenu {{ background-color: {panel}; color: {text}; }}
QMenu::item:selected {{ background-color: {border}; }}

QPlainTextEdit {{
    background-color: {editor};
    color: {text};
    border: 1px solid {border};
    padding: 8px;
    selection-background-color: {border};
}}

QLabel {{ color: {text}; }}
QGroupBox {{ color: {text}; border: 1px solid {border}; margin-top: 10px; padding-top: 6px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; }}
QRadioButton, QCheckBox {{ color: {text}; }}

QComboBox, QDoubleSpinBox, QSpinBox {{
    background-color: {editor};
    color: {text};
    border: 1px solid {border};
    padding: 3px 6px;
}}
QComboBox QAbstractItemView {{ background-color: {panel}; color: {text}; }}

QPushButton {{
    background-color: {border};
    color: #FFFFFF;
    border: none;
    padding: 8px 18px;
    border-radius: 3px;
}}
QPushButton:hover {{ background-color: {accent}; }}
QPushButton:disabled {{ background-color: {panel}; color: {muted}; }}

QProgressBar {{ border: 1px solid {border}; color: {text}; text-align: center; }}
QProgressBar::chunk {{ background-color: {accent}; }}

QStatusBar {{ background-color: {panel}; color: {text}; }}
QSplitter::handle {{ background-color: {border}; }}
""".format(**COLORS)
