"""Shared filesystem paths for the reproducibility package."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIGDIR = ROOT / "figures"
DATADIR = ROOT / "data"
HORIZON_FILE = DATADIR / "horizon_sweep.json"
SIMPLEX_FILE = DATADIR / "acceleration_simplex.json"
