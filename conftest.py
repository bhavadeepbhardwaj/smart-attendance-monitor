"""Make src/ importable so tests can `import db`, `import recognizer`."""

import sys
from pathlib import Path

sys.path.insert(0, str((Path(__file__).parent / "src").resolve()))
