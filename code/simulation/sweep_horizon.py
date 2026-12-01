"""Reoptimize the six-state controls for terminal chi-square at a range of final times.

For each final time T, the static control and a 20-slice timed control are optimized
independently for acceleration (minimize chi^2(T)) and delay (maximize chi^2(T)).
Output: data/figS4_horizon_sweep.json, used by Fig. S4 and SI Table S6.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import direct, fmin_l_bfgs_b, minimize

from common.io_utils import write_json
from common.paths import DATA
from model import fl_model as fm
from model.fl_dynamics import endpoint_static, evolve_protocol
from model.fl_gradients import sliced_value_gradient, static_value_gradient

SLICES = 20
FINAL_TIMES = {
    "acceleration": [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.20, 2.50, 3.00, 3.50, 4.00],
    "deceleration": [0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 2.50, 3.00, 3.50, 4.00, 5.00, 6.00, 8.00],
}
# Final times at which the static optimum is checked by a global search.
ANCHOR_TIMES = {"acceleration": [1.0, 2.2, 4.0], "deceleration": [1.5, 4.0, 8.0]}
TASKS = {
    # q0, ymin, maximize, chi-square reference protocol, reference static control, seed
    "acceleration": (fm.Q_ACCEL, fm.YMIN_ACCEL, False, fm.PROTO_ACCEL, fm.Y_STATIC_ACCEL, 14159),
    "deceleration": (fm.Q_DELAY, fm.YMIN_DELAY, True, fm.PROTO_DELAY, fm.Y_STATIC_DELAY, 27182),
}


def best_lbfgs(objective, starts, bounds, **options):
    """Run L-BFGS-B from every start and keep the lowest objective."""
    best = None
    for start in starts:
        point, value, _ = fmin_l_bfgs_b(
            objective, np.asarray(start, dtype=float).ravel(), bounds=bounds, maxls=20, **options
        )
        if best is None or value < best[1]:
            best = (point, float(value))
    return best


def protocol_on_grid(protocol, slices):
    """Sample a staged protocol at the midpoints of equal slices, with time rescaled to [0, 1]."""
    boundaries = np.r_[0.0, np.cumsum(protocol.durations) / protocol.horizon]
    midpoints = (np.arange(slices) + 0.5) / slices
    stage = np.minimum(np.searchsorted(boundaries, midpoints, side="right") - 1,
                       len(protocol.durations) - 1)
    return protocol.stages[stage]


def gains(timed, static, extreme, maximize):
    if maximize:
        return {"gain_static": timed / static, "gain_extreme": timed / extreme}
    return {"gain_static": static / timed, "gain_extreme": extreme / timed}


def optimize_at(task, horizon, static_starts, timed_starts, log_objective=False):
    """Best static and 20-slice timed controls at one final time, from the given starts.

    With log_objective, the timed search minimizes ln chi^2 (acceleration) or -ln chi^2
    (delay); this keeps the stopping tests meaningful when chi^2(T) is very small.
    """
    q0, ymin, maximize, *_ = TASKS[task]
    sign = -1.0 if maximize else 1.0

    def static_objective(control):
        value, gradient = static_value_gradient(q0, control, horizon)
        return sign * value, sign * gradient

    point, value = best_lbfgs(static_objective, static_starts, [(ymin, 1.0)] * fm.M,
                              maxiter=220, maxfun=550, pgtol=1e-10, factr=80)
    static_control = np.clip(point, ymin, 1.0)
    static_value = sign * value

    def timed_objective(flat_control):
        value, gradient = sliced_value_gradient(flat_control, q0, horizon, SLICES, maximize)
        if log_objective:  # value = sign * chi^2
            return sign * np.log(sign * value), gradient / (sign * value)
        return value, gradient

    timed_starts = [*timed_starts, np.tile(static_control, (SLICES, 1))]
    point, value = best_lbfgs(timed_objective, timed_starts, [(ymin, 1.0)] * (SLICES * fm.M),
                              maxiter=170, maxfun=420, pgtol=2e-9, factr=160)
    timed_control = np.clip(point.reshape(SLICES, fm.M), ymin, 1.0)
    timed_value = sign * sliced_value_gradient(timed_control.ravel(), q0, horizon, SLICES, maximize)[0]

    extreme_control = np.full(fm.M, ymin) if maximize else np.ones(fm.M)
    extreme_value = endpoint_static(q0, extreme_control, horizon)
    return {
        "T": horizon,
        "timed": float(timed_value),
        "static": float(static_value),
        "extreme": float(extreme_value),
        **{k: float(v) for k, v in gains(timed_value, static_value, extreme_value, maximize).items()},
        "bound_fraction": float(np.mean((timed_control < ymin + 1e-6) | (timed_control > 1.0 - 1e-6))),
        "timed_control": timed_control.tolist(),
        "static_control": static_control.tolist(),
    }


def better(new, old, maximize, key):
    return new[key] > old[key] if maximize else new[key] < old[key]


def sweep(task, refinement_passes=3):
    """Optimize at every final time in increasing order, then refine from neighboring solutions."""
    _, ymin, maximize, reference, reference_static, seed = TASKS[task]
    reference_grid = protocol_on_grid(reference, SLICES)
    times = FINAL_TIMES[task]
    records = []
    for index, horizon in enumerate(times):
        rng = np.random.default_rng(seed + index)
        previous = records[-1] if records else None
        static_starts = [previous["static_control"]] if previous else []
        static_starts += [reference_static, np.ones(fm.M), np.full(fm.M, ymin)]
        static_starts += list(ymin + (1.0 - ymin) * rng.random((5, fm.M)))
        timed_starts = [previous["timed_control"]] if previous else []
        timed_starts += [reference_grid, np.ones((SLICES, fm.M)), np.full((SLICES, fm.M), ymin)]
        if horizon >= 0.75:
            timed_starts.append(np.where(rng.random((SLICES, fm.M)) < 0.5, 1.0, ymin))
        records.append(optimize_at(task, horizon, static_starts, timed_starts))

    # A solution at one final time is a good start at its neighbors. Restart every final
    # time from its own and its neighbors' solutions, with ln chi^2 as the timed objective,
    # and keep any improvement.
    for _ in range(refinement_passes):
        improved = False
        for index, horizon in enumerate(times):
            near = [records[j] for j in (index, index - 1, index + 1) if 0 <= j < len(times)]
            trial = optimize_at(task, horizon, [r["static_control"] for r in near],
                                [r["timed_control"] for r in near], log_objective=True)
            old = records[index]
            for kind in ("static", "timed"):
                if better(trial, old, maximize, kind):
                    improved = improved or abs(trial[kind] / old[kind] - 1.0) > 1e-9
                    old[kind] = trial[kind]
                    old[f"{kind}_control"] = trial[f"{kind}_control"]
            timed_control = np.asarray(old["timed_control"])
            old["bound_fraction"] = float(np.mean((timed_control < ymin + 1e-6) | (timed_control > 1.0 - 1e-6)))
            old.update({k: float(v) for k, v in gains(old["timed"], old["static"], old["extreme"], maximize).items()})
        if not improved:
            break
    for record in records:
        print(f"{task} T={record['T']:g} gain/extreme={record['gain_extreme']:.6g} "
              f"gain/static={record['gain_static']:.6g} at bound={record['bound_fraction']:.4f}", flush=True)
    return records


def reference_endpoint(task):
    """Gains of the chi-square reference protocol at its own final time (stars in Fig. S4)."""
    q0, ymin, maximize, reference, reference_static, _ = TASKS[task]
    horizon = float(reference.horizon)
    final = evolve_protocol(q0, reference)
    timed = float(final @ final)
    static = endpoint_static(q0, reference_static, horizon)
    extreme = endpoint_static(q0, np.full(fm.M, ymin) if maximize else np.ones(fm.M), horizon)
    return {"T": horizon, "timed": timed, "static": float(static), "extreme": float(extreme),
            **{k: float(v) for k, v in gains(timed, static, extreme, maximize).items()}}


def global_static_check(task, horizon, seed, random_starts=30):
    """Static optimum from DIRECT followed by multistart L-BFGS-B refinement."""
    q0, ymin, maximize, *_ = TASKS[task]
    sign = -1.0 if maximize else 1.0
    rng = np.random.default_rng(seed)

    def objective(control):
        value, gradient = static_value_gradient(q0, control, horizon)
        return sign * value, sign * gradient

    bounds = [(ymin, 1.0)] * fm.M
    coarse = direct(lambda y: objective(y)[0], bounds, maxfun=12000,
                    locally_biased=True, f_min_rtol=1e-9)
    starts = [np.full(fm.M, ymin), np.ones(fm.M), np.asarray(coarse.x)]
    starts += list(ymin + (1.0 - ymin) * rng.random((random_starts, fm.M)))
    best = min(
        (minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
                  options={"maxiter": 1500, "ftol": 1e-15, "gtol": 1e-10, "maxls": 60})
         for start in starts),
        key=lambda result: result.fun,
    )
    return {"T": horizon, "endpoint": float(sign * best.fun),
            "control": np.clip(best.x, ymin, 1.0).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA / "figS4_horizon_sweep.json")
    args = parser.parse_args()
    data = {
        "metadata": {
            "timed_slices": SLICES,
            "control_bounds": "[ymin,1] on every edge and slice",
            "propagation": "exact symmetric matrix exponentials",
            "gradient": "exact divided-difference Frechet derivative",
            "optimization": "multistart L-BFGS-B at every final time; static controls separately reoptimized",
            "note": "Values are best-found numerical optima, not certified global optima.",
            "static_anchor_checks": "DIRECT followed by 30 multistart L-BFGS-B refinements",
        }
    }
    for task in TASKS:
        data[task] = {"records": sweep(task), "headline_exact": reference_endpoint(task)}
    data["static_anchor_checks"] = {
        task: [global_static_check(task, horizon, 9000 + 100 * (task == "deceleration") + offset)
               for offset, horizon in enumerate(times)]
        for task, times in ANCHOR_TIMES.items()
    }
    write_json(args.output, data, indent=2)
    print("Saved", args.output)


if __name__ == "__main__":
    main()
