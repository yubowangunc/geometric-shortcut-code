#!/usr/bin/env bash
# figures: draw all figures from the saved data (default)
# quick:   reduced sweeps as a workflow check (writes *_quick.json), then numbers and figures
# full:    rerun the network and robustness sweeps, then numbers and figures
# The Fig. 1 optimization is separate: python run.py optimize-kl
set -euo pipefail
cd "$(dirname "$0")"

if [[ -n "${PYTHON:-}" ]]; then
  python_bin="$PYTHON"
elif [[ -x .venv/bin/python ]]; then
  python_bin="$PWD/.venv/bin/python"
else
  python_bin=python3
fi
export OMP_NUM_THREADS=1
mode="${1:-figures}"
case "$mode" in
  figures|quick|full) ;;
  *) echo "Usage: $0 [figures|quick|full]" >&2; exit 2 ;;
esac

if [[ "$mode" == quick ]]; then
  "$python_bin" run.py check-theory
  "$python_bin" run.py topology 1.0 4 data/fig2_topology_sweep_quick.json 6
  "$python_bin" run.py random-graphs --quick
  "$python_bin" run.py robustness --quick
elif [[ "$mode" == full ]]; then
  "$python_bin" run.py check-theory
  "$python_bin" run.py check-optimizer
  "$python_bin" run.py horizon
  "$python_bin" run.py topology
  "$python_bin" run.py random-graphs
  "$python_bin" run.py robustness
fi
if [[ "$mode" != figures ]]; then
  "$python_bin" run.py numbers > /dev/null
  "$python_bin" run.py network-table
fi
"$python_bin" run.py figures
echo "Finished ($mode): figures are in ../figures."
