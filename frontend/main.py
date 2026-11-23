"""Start the CSG:Onyx editor.

    python frontend/main.py        (or: python -m frontend)
"""

import sys
from pathlib import Path

# Make the project root importable when this file is run as a script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main():
    from PySide6.QtWidgets import QApplication

    from frontend.window import MainWindow

    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
