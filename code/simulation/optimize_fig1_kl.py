"""Optimize the six-state controls of Fig. 1 with terminal KL as the objective.

Output: data/fig1_kl_optimization.json, used by Fig. 1, Fig. S3, and SI Tables S4 and S5.
"""

import argparse
import hashlib
import itertools
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import expm
from scipy.optimize import minimize

from common.paths import BASE, DATA
from common.io_utils import write_json
from model import fl_model as model
from model.fl_dynamics import controls_at_times, evolve_protocol, sample_protocol
from model.fl_kl_control import kl_value_gradient, value_gradients


def objective(q0, durations, maximize):
    """Scale KL by its logarithm, preserving the minimizer or maximizer."""
    sign = -1.0 if maximize else 1.0

    def evaluate(flat_controls):
        controls = np.asarray(flat_controls).reshape(len(durations), model.M)
        value, gradient, _, _ = value_gradients(q0, controls, durations)
        return sign * np.log(value), sign * gradient.ravel() / value

    return evaluate


def optimize_controls(q0, durations, ymin, maximize, start):
    """Search all edge controls independently, with no binary-control constraint."""
    result = minimize(
        objective(q0, durations, maximize), np.asarray(start).ravel(), jac=True,
        method="L-BFGS-B", bounds=[(ymin, 1.0)] * np.size(start),
        options={"maxiter": 2000, "ftol": 2e-13, "gtol": 2e-8, "maxls": 60, "maxcor": 20},
    )
    controls = result.x.reshape(len(durations), model.M)
    value = value_gradients(q0, controls, durations)[0]
    return {
        "kl": value, "controls": controls, "durations": np.asarray(durations),
        "success": bool(result.success), "message": str(result.message),
        "iterations": int(result.nit), "evaluations": int(result.nfev),
    }


def ranking(result, maximize):
    return -result["kl"] if maximize else result["kl"]


def compress(controls, durations, tolerance=1e-8):
    """Merge consecutive identical controls and remove zero-duration stages."""
    rows, lengths = [], []
    for control, duration in zip(controls, durations):
        if duration <= 1e-12:
            continue
        if rows and np.max(np.abs(control - rows[-1])) < tolerance:
            lengths[-1] += float(duration)
        else:
            rows.append(np.asarray(control).copy())
            lengths.append(float(duration))
    return np.asarray(rows), np.asarray(lengths)


def release_shared_switches(controls, durations, horizon):
    """Give simultaneous edge switches separate, initially zero-duration stages."""
    rows, lengths = [controls[0].copy()], [durations[0]]
    for control, duration in zip(controls[1:], durations[1:]):
        current = rows[-1].copy()
        changed = np.flatnonzero(np.abs(control - current) > 1e-8)
        for edge in changed:
            current = current.copy()
            current[edge] = control[edge]
            rows.append(current)
            lengths.append(0.0)
        lengths[-1] += duration
    return np.asarray(rows), np.asarray(lengths) * horizon / np.sum(lengths)


def refine_stages(q0, controls, durations, horizon, ymin, maximize):
    """Optimize stage controls and durations together at fixed total time."""
    count = len(durations)
    size = controls.size
    sign = -1.0 if maximize else 1.0

    def evaluate(parameters):
        values = parameters[:size].reshape(count, model.M)
        times = parameters[size:] * horizon
        value, dy, dt, _ = value_gradients(q0, values, times)
        gradient = np.r_[dy.ravel(), horizon * dt]
        return sign * np.log(value), sign * gradient / value

    constraint_gradient = np.r_[np.zeros(size), np.ones(count)]
    result = minimize(
        evaluate, np.r_[controls.ravel(), durations / horizon], jac=True,
        method="SLSQP", bounds=[(ymin, 1.0)] * size + [(0.0, 1.0)] * count,
        constraints={"type": "eq", "fun": lambda x: np.sum(x[size:]) - 1,
                     "jac": lambda x: constraint_gradient},
        options={"maxiter": 1500, "ftol": 2e-13},
    )
    rows = np.clip(result.x[:size].reshape(count, model.M), ymin, 1)
    lengths = np.maximum(result.x[size:], 0)
    lengths *= horizon / lengths.sum()
    rows, lengths = compress(rows, lengths)
    value = value_gradients(q0, rows, lengths)[0]
    return {
        "kl": value, "controls": rows, "durations": lengths,
        "success": bool(result.success), "message": str(result.message),
        "iterations": int(result.nit), "evaluations": int(result.nfev),
    }


def verify_gradient(q0, horizon, ymin, rng):
    """Check derivatives with independent matrix-exponential propagation."""
    controls = rng.uniform(ymin + 0.05, 0.95, (4, model.M))
    durations = np.full(4, horizon / 4)
    value, dy, dt, q = value_gradients(q0, controls, durations)

    def independent(rows, lengths):
        state = q0.copy()
        for row, length in zip(rows, lengths):
            state = expm(-model.laplacian(row) * length) @ state
        return kl_value_gradient(state)[0]

    step = 2e-6
    finite_y = np.empty_like(dy)
    for k, e in np.ndindex(controls.shape):
        plus, minus = controls.copy(), controls.copy()
        plus[k, e] += step
        minus[k, e] -= step
        finite_y[k, e] = (independent(plus, durations) - independent(minus, durations)) / (2 * step)
    finite_t = np.empty_like(dt)
    for k in range(len(dt)):
        plus, minus = durations.copy(), durations.copy()
        plus[k] += step
        minus[k] -= step
        finite_t[k] = (independent(controls, plus) - independent(controls, minus)) / (2 * step)
    scale = max(np.max(np.abs(dy)), np.max(np.abs(dt)))
    error = max(np.max(np.abs(dy - finite_y)), np.max(np.abs(dt - finite_t)))
    assert error / scale < 1e-6
    assert abs(model.kl_from_q(q) - value) < 2e-14
    return {"max_absolute_error": float(error), "scaled_error": float(error / scale)}


def run_case(name, q0, horizon, ymin, old_protocol, old_static, static_starts, timed_starts, seed):
    started = time.perf_counter()
    maximize = name == "delay"
    rng = np.random.default_rng(seed)
    choose = lambda result: ranking(result, maximize)
    verification = verify_gradient(q0, horizon, ymin, rng)
    print(name, "gradient check", verification, flush=True)

    corners = np.asarray(list(itertools.product((ymin, 1.0), repeat=model.M)))
    corner_values = [value_gradients(q0, row[None], [horizon])[0] for row in corners]
    corner_order = np.argsort(corner_values)
    if maximize:
        corner_order = corner_order[::-1]
    starts = [old_static, np.ones(model.M), np.full(model.M, ymin)]
    starts.extend(corners[corner_order[:8]])
    starts.extend(rng.uniform(ymin, 1, (static_starts, model.M)))
    static_runs = [optimize_controls(q0, [horizon], ymin, maximize, np.asarray(start)[None]) for start in starts]
    best_static = min(static_runs, key=choose)
    print(name, "static KL =", best_static["kl"], "from", len(starts), "starts", flush=True)

    grid_results, grid_summary, refine_seeds = [], [], []
    for count in (20, 40, 80):
        durations = np.full(count, horizon / count)
        centers = (np.arange(count) + 0.5) * horizon / count
        starts = [controls_at_times(old_protocol, centers),
                  np.repeat(best_static["controls"], count, axis=0)]
        if grid_results:
            starts.insert(0, np.repeat(grid_results[-1]["controls"], 2, axis=0))
        else:
            starts += [np.ones((count, model.M)), np.full((count, model.M), ymin)]
        random_count = timed_starts if count == 20 else max(2, timed_starts // 4)
        starts.extend(rng.uniform(ymin, 1, (random_count, count, model.M)))
        runs = []
        for index, start in enumerate(starts):
            result = optimize_controls(q0, durations, ymin, maximize, start)
            runs.append(result)
            if index % 4 == 0:
                print(name, "K =", count, "start", index + 1, "/", len(starts), "KL =", result["kl"], flush=True)
        runs.sort(key=choose)
        best = runs[0]
        grid_results.append(best)
        refine_seeds.extend(runs[:2])
        at_bound = np.minimum(np.abs(best["controls"] - ymin), np.abs(best["controls"] - 1)) < 1e-6
        grid_summary.append({"slices": count, "starts": len(starts), "best_kl": best["kl"],
                             "at_bound_fraction": float(at_bound.mean()),
                             "runs": [{k: r[k] for k in ("kl", "success", "message", "iterations", "evaluations")} for r in runs]})
        print(name, "K =", count, "best KL =", best["kl"], flush=True)

    seeds = [(old_protocol.stages, old_protocol.durations, "previous chi2 protocol")]
    seen = set()
    for result in refine_seeds:
        binary = np.where(result["controls"] >= (1 + ymin) / 2, 1.0, ymin)
        for rows, label in [(binary, "grid bounds"), (result["controls"], "continuous grid")]:
            rows, durations = compress(rows, result["durations"])
            key = np.round(rows, 5).tobytes()
            if key not in seen:
                seeds.append((rows, durations, label))
                seen.add(key)
    refined = []
    for rows, durations, label in seeds:
        result = refine_stages(q0, rows, durations, horizon, ymin, maximize)
        result["seed"] = label
        refined.append(result)
        print(name, "free times", label, len(result["durations"]), "stages, KL =", result["kl"], flush=True)

    # Test separate edge switch times in both possible orders of shared events.
    for result in sorted(refined, key=choose)[:2]:
        for reverse in (False, True):
            rows, durations = result["controls"], result["durations"]
            if reverse:
                rows = rows[:, ::-1]
            rows, durations = release_shared_switches(rows, durations, horizon)
            if reverse:
                rows = rows[:, ::-1]
            candidate = refine_stages(q0, rows, durations, horizon, ymin, maximize)
            candidate["seed"] = "separate edge switches, reverse=" + str(reverse)
            refined.append(candidate)
            print(name, candidate["seed"], "KL =", candidate["kl"], flush=True)

    best = min(refined + grid_results, key=choose)
    protocol = model.Protocol(best["controls"], best["durations"])
    independent_q = evolve_protocol(q0, protocol)
    terminal_kl = kl_value_gradient(independent_q)[0]
    assert abs(terminal_kl - best["kl"]) / terminal_kl < 2e-10
    _, trace = sample_protocol(q0, protocol, n=1201)
    probabilities = model.PI + model.SQRT_PI * trace
    trace_kl = np.array([kl_value_gradient(q)[0] for q in trace])
    assert np.max(np.abs(probabilities.sum(axis=1) - 1)) < 1e-12
    assert probabilities.min() > 0
    assert np.max(np.diff(trace_kl)) < 1e-11
    assert abs(protocol.horizon - horizon) < 1e-10
    assert best["controls"].min() >= ymin - 1e-12 and best["controls"].max() <= 1 + 1e-12

    extreme = np.full(model.M, ymin) if maximize else np.ones(model.M)
    extreme_kl = kl_value_gradient(expm(-model.laplacian(extreme) * horizon) @ q0)[0]
    old_kl = kl_value_gradient(evolve_protocol(q0, old_protocol))[0]
    old_static_kl = kl_value_gradient(expm(-model.laplacian(old_static) * horizon) @ q0)[0]
    assert (terminal_kl >= old_kl * (1 - 1e-8)) if maximize else (terminal_kl <= old_kl * (1 + 1e-8))
    gain = terminal_kl / extreme_kl if maximize else extreme_kl / terminal_kl
    static_gain = terminal_kl / best_static["kl"] if maximize else best_static["kl"] / terminal_kl
    improvement = terminal_kl / old_kl - 1 if maximize else 1 - terminal_kl / old_kl
    return {
        "objective": "maximize terminal KL" if maximize else "minimize terminal KL",
        "horizon": horizon, "ymin": ymin, "seed": seed,
        "initial_probability": model.p_from_q(q0).tolist(),
        "extreme_kl": extreme_kl, "old_chi2_timed_kl": old_kl,
        "old_chi2_static_kl": old_static_kl,
        "static": best_static, "timed": best, "grid_convergence": grid_summary,
        "refined_runs": refined, "static_start_count": len(static_runs),
        "static_run_values": [result["kl"] for result in static_runs],
        "gain_over_extreme": gain, "gain_over_static": static_gain,
        "improvement_over_previous_percent": 100 * improvement,
        "gradient_check": verification,
        "validation": {"independent_kl": terminal_kl,
                       "mass_error": float(np.max(np.abs(probabilities.sum(axis=1) - 1))),
                       "minimum_probability": float(probabilities.min()),
                       "maximum_kl_increase": float(np.max(np.diff(trace_kl)))},
        "elapsed_seconds": time.perf_counter() - started,
    }


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static-starts", type=int, default=80)
    parser.add_argument("--timed-starts", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261108)
    args = parser.parse_args()
    result = {
        "description": "Fresh terminal-KL optimization for Figure 1; fixed original physical model and horizons.",
        "model": {"energies": model.E.tolist(), "edges_zero_based": model.EDGES.tolist(),
                  "equilibrium": model.PI.tolist(), "conductances": model.GBAR.tolist()},
        "method": "Exact matrix-exponential derivatives, multistart L-BFGS-B on 20/40/80 time slices, then joint control/time refinement by SLSQP.",
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "source_sha256": {
            str(path.relative_to(BASE)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [Path(__file__).resolve(), Path(model.__file__),
                         BASE / "model/fl_kl_control.py"]
        },
    }
    cases = [("acceleration", model.Q_ACCEL, model.T_ACCEL, model.YMIN_ACCEL, model.PROTO_ACCEL, model.Y_STATIC_ACCEL),
             ("delay", model.Q_DELAY, model.T_DELAY, model.YMIN_DELAY, model.PROTO_DELAY, model.Y_STATIC_DELAY)]
    for index, case in enumerate(cases):
        result[case[0]] = run_case(*case, args.static_starts, args.timed_starts, args.seed + index)
        write_json(DATA / "fig1_kl_optimization.json", result, default=json_default)
        print("RESULT", case[0], result[case[0]]["timed"]["kl"], "gain", result[case[0]]["gain_over_extreme"], flush=True)


if __name__ == "__main__":
    main()
