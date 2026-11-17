import sys
from pathlib import Path

# scriptlang modules import each other by bare name (import tokenizer),
# same as when the frontend runs, so put both folders on the path.
ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "scriptlang"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
