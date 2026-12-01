#!/usr/bin/env bash
# Create a local environment using the selected Python installation.
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${PYTHON:-python3}"
"$python_bin" -m venv .venv
.venv/bin/python -m pip install --disable-pip-version-check -r environment/requirements.txt
.venv/bin/python -m pip check
echo "Environment ready: code/.venv/bin/python"
