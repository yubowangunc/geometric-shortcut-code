#!/usr/bin/env python3
"""Reproduce the barrier-gating examples, checks, data, and figures.

The public API of this module is kept compatible with the original monolithic
script.  Implementation now lives in focused modules:

* ``fl_model.py``: six-state reversible network and headline protocols.
* ``fl_dynamics.py``: exact matrix-exponential propagation and sampling.
* ``fl_gradients.py``: exact Frechet gradients and static optimization.
* ``fl_analysis.py``: diagnostics, robustness data, and cache I/O.
* ``fl_figures.py``: publication figure builders.
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("MPLCONFIGDIR", str(__import__("pathlib").Path(__file__).resolve().parent / "tmp" / "matplotlib"))

from fl_analysis import (  # noqa: F401
    endpoint_metrics, load_cached_studies, modal_geometry_data, pmp_consistency,
    robustness_data, save_data, switching_scores,
)
from fl_dynamics import (  # noqa: F401
    controls_at_times, effective_rate, endpoint_static, evolve_protocol,
    greedy_edge_scores, propagator, protocol_propagator, sample_protocol,
    sample_static,
)
from fl_figures import (  # noqa: F401
    draw_network, make_horizon_figure, make_initial_ensemble_figure,
    make_main_figure, make_modal_geometry_figure, make_pmp_figure,
    make_robustness_figure,
)
from fl_gradients import (  # noqa: F401
    frechet_slice, gradient_check, optimize_static, sliced_value_gradient,
    static_kkt, static_value_gradient,
)
from fl_model import *  # noqa: F401,F403
from fl_paths import DATADIR, FIGDIR, HORIZON_FILE, ROOT, SIMPLEX_FILE  # noqa: F401


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=300,
                        help="Monte Carlo samples per robustness point")
    parser.add_argument("--reoptimize-static", action="store_true",
                        help="rerun DIRECT plus 80 multistart refinements (slower)")
    args = parser.parse_args()
    FIGDIR.mkdir(parents=True, exist_ok=True)
    DATADIR.mkdir(parents=True, exist_ok=True)
    metrics = endpoint_metrics()
    if args.reoptimize_static:
        reoptimized = {
            "acceleration": optimize_static(Q_ACCEL, T_ACCEL, YMIN_ACCEL, False),
            "deceleration": optimize_static(Q_DELAY, T_DELAY, YMIN_DELAY, True),
        }
        metrics["static_reoptimization"] = reoptimized
        with (DATADIR / "static_reoptimization.json").open("w", encoding="utf-8") as fh:
            json.dump(reoptimized, fh, indent=2)
    robust = robustness_data(samples=args.samples)
    horizon, simplex = load_cached_studies()
    make_main_figure(metrics)
    make_horizon_figure(horizon)
    make_pmp_figure()
    make_modal_geometry_figure()
    make_robustness_figure(robust)
    make_initial_ensemble_figure(simplex)
    save_data(metrics, robust)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
