"""Single entry point: `python run.py <task>`; run with --help to list the tasks."""

import argparse
import runpy
import sys
import unittest
from pathlib import Path

TASKS = {
    # figures (drawn from the saved data in data/)
    "fig1": "plotting.make_fig1",
    "fig2": "plotting.make_fig2",
    "fig-s1": "plotting.make_fig_s1",
    "fig-s2": "plotting.make_fig_s2",
    "fig-s3": "plotting.make_fig_s3",
    "fig-s4": "plotting.make_fig_s4",
    "fig-s5": "plotting.make_fig_s5",
    # computations that write data/
    "optimize-kl": "simulation.optimize_fig1_kl",
    "topology": "simulation.sweep_topology",
    "random-graphs": "simulation.random_graphs",
    "horizon": "simulation.sweep_horizon",
    "robustness": "simulation.sweep_robustness",
    # numbers and checks quoted in the Supplemental Material
    "numbers": "analysis.six_state_numbers",
    "network-table": "analysis.network_table",
    "bottleneck-modes": "analysis.bottleneck_modes",
    "three-state": "analysis.three_state_example",
    "check-theory": "analysis.derivation_checks",
    "check-optimizer": "analysis.validate_optimizer",
}
FIGURES = [task for task in TASKS if task.startswith("fig")]


def run(task, arguments=()):
    sys.argv = [TASKS[task], *arguments]
    runpy.run_module(TASKS[task], run_name="__main__")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=[*TASKS, "figures", "test"])
    parser.add_argument("arguments", nargs=argparse.REMAINDER,
                        help="Arguments forwarded to the selected script.")
    args = parser.parse_args()
    if args.task == "test":
        suite = unittest.defaultTestLoader.discover(str(Path(__file__).parent / "tests"))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if result.wasSuccessful() else 1)
    if args.task == "figures":
        for task in FIGURES:
            run(task)
        return
    run(args.task, args.arguments)


if __name__ == "__main__":
    main()
