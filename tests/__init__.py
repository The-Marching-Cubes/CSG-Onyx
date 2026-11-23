import sys
from pathlib import Path

# Tests import the packages from the project root (scriptlang, meshing,
# viewport, frontend), the same way the app does.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
