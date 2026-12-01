"""Randomized initial-probability and state-energy sweeps on the six-state graph.

Output: data/figS5_robustness.json, used by Fig. S5.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import gammaincinv

from common.io_utils import write_json
from common.paths import DATA
from common.sweep_lib import (
    all_open_spectrum,
    build_instances,
    multistart,
    open_arrival,
    open_cost,
    q_from_p,
)
from model import fl_model


SLICES = 30
NORMALIZED_HORIZON = 2.0
YMIN = 0.05
STARTS = 2
BATCH_SIZE = 50
TIME_SAVING_THRESHOLD = 0.5
RESULT_FIELDS = ("gamma1", "chi2_open", "chi2_timed", "saving_gamma1")


def sample_conditions(count, seed):
    """Use common random draws within each sweep and reuse the uniform initial probabilities."""
    rng = np.random.default_rng(seed)
    uniforms = rng.uniform(np.finfo(float).eps, 1, size=(count, fl_model.N))
    standard_energies = rng.standard_normal((count, fl_model.N))
    nominal_energies = np.broadcast_to(fl_model.E, standard_energies.shape)

    initial_conditions = []
    for alpha in (0.3, 1.0, 3.0):
        weights = gammaincinv(alpha, uniforms)
        probabilities = weights / weights.sum(axis=1, keepdims=True)
        initial_conditions.append({
            "alpha": alpha, "p0": probabilities, "energies": nominal_energies,
        })

    energy_conditions = [
        {"sigma_E": width, "p0": initial_conditions[1]["p0"],
         "energies": width * standard_energies}
        for width in (0.3, 1.0, 2.0)
    ]
    return {"initial_probabilities": initial_conditions, "state_energies": energy_conditions}


def solve_batch(probabilities, energies, iterations, seed):
    edges = [tuple(edge) for edge in fl_model.EDGES]
    laplacians, equilibrium, _ = build_instances(
        fl_model.N, edges, energies, np.zeros((len(energies), len(edges)))
    )
    rates, _ = all_open_spectrum(laplacians)
    gamma1 = rates[:, 1]
    laplacians /= gamma1[:, None, None, None]
    residual = q_from_p(probabilities, equilibrium)
    best, _ = multistart(
        laplacians, equilibrium, residual, NORMALIZED_HORIZON, K=SLICES, ymin=YMIN,
        iters=iterations, kind="chi2", starts=STARTS, seed=seed,
    )
    baseline = open_cost(laplacians, residual, NORMALIZED_HORIZON, equilibrium, "chi2")
    # All-open itself is a feasible candidate, using the same spectral baseline.
    timed = np.minimum(best, baseline)
    arrival = open_arrival(laplacians, residual, timed)
    saving = np.maximum(arrival - NORMALIZED_HORIZON, 0.0)
    results = np.column_stack((gamma1, baseline, timed, saving))
    if not np.isfinite(results).all() or np.any(timed <= 0):
        raise ValueError("A sweep instance produced an invalid cost or arrival time.")
    return results


def solve_sweeps(conditions, count, iterations, seed, workers):
    groups = [group for sweep in conditions.values() for group in sweep]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        pending = {}
        for group in groups:
            group["results"] = np.empty((count, len(RESULT_FIELDS)))
            for offset in range(0, count, BATCH_SIZE):
                window = slice(offset, min(count, offset + BATCH_SIZE))
                future = pool.submit(
                    solve_batch, group["p0"][window], group["energies"][window],
                    iterations, seed + 1 + offset // BATCH_SIZE,
                )
                pending[future] = group, window
        for batch, future in enumerate(as_completed(pending), start=1):
            group, window = pending[future]
            group["results"][window] = future.result()
            if batch % 6 == 0 or batch == len(pending):
                print(f"Completed {batch}/{len(pending)} batches", flush=True)

    for group in groups:
        gamma1, baseline, timed, saving = group.pop("results").T
        group.update(dict(zip(RESULT_FIELDS, (gamma1, baseline, timed, saving), strict=True)))
        group["summary"] = {
            "median_saving_gamma1": float(np.median(saving)),
            "p90_saving_gamma1": float(np.percentile(saving, 90)),
            "fraction_at_least_half": float(np.mean(saving >= TIME_SAVING_THRESHOLD)),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run a small workflow check.")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.workers < 1 or args.seed < 0:
        parser.error("Workers must be positive and the seed must be nonnegative.")

    count, iterations = (20, 60) if args.quick else (1000, 400)
    default_name = "figS5_robustness_quick.json" if args.quick else "figS5_robustness.json"
    output = args.output or DATA / default_name
    conditions = sample_conditions(count, args.seed)
    solve_sweeps(conditions, count, iterations, args.seed, args.workers)
    data = {
        "seed": args.seed,
        "instances_per_setting": count,
        "normalized_horizon": NORMALIZED_HORIZON,
        "slices": SLICES,
        "ymin": YMIN,
        "starts": STARTS,
        "iterations": iterations,
        "batch_size": BATCH_SIZE,
        "time_saving_threshold": TIME_SAVING_THRESHOLD,
        "edges_zero_based": fl_model.EDGES.tolist(),
        **conditions,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        scratch = Path(temporary) / output.name
        write_json(scratch, data, indent=None, default=np.ndarray.tolist)
        scratch.replace(output)
    print(f"Saved {6 * count} optimized instances to {output}", flush=True)


if __name__ == "__main__":
    # Use the importable worker name when the command is dispatched through run.py.
    from simulation.sweep_robustness import main as run

    run()
