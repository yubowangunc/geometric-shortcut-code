"""Small, explicit helpers for UTF-8 JSON input and output."""

import json
from pathlib import Path


def read_json(path):
    """Read a JSON file; missing or malformed data should stop the calculation."""
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, data, *, indent=1, default=None):
    """Write results and close the file before the next computation starts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=indent, default=default)
