"""Project paths resolved from this file, independent of the working directory."""

from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
PAPER = BASE.parent
DATA = BASE / "data"
FIG = PAPER / "figures"
