#!/usr/bin/env python3
"""Recompute the long horizon-sweep and initial-state optimization studies.

The default ``simulate.py`` command regenerates all figures from the cached,
publication-grade JSON files.  This script reproduces those slower caches with
checkpointing.  Run ``python reoptimize_studies.py --help`` for commands.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from scipy.optimize import fmin_l_bfgs_b

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

_spec = importlib.util.spec_from_file_location("barrier_simulation", ROOT / "simulate.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("Could not import simulate.py")
sim = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = sim
_spec.loader.exec_module(sim)

HORIZON_SLICES = 20
ENSEMBLE_SLICES = 12
ENSEMBLE_COUNT = 40
ENSEMBLE_SEED = 314159

HORIZON_GRIDS = {
    "acceleration": np.array(
        [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.20, 2.50, 3.00, 3.50, 4.00]
    ),
    "deceleration": np.array(
        [0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 2.50, 3.00, 3.50, 4.00, 5.00, 6.00, 8.00]
    ),
}
WORK_FILES = {
    "acceleration": DATA / "horizon_work_acc.json",
    "deceleration": DATA / "horizon_work_dec.json",
}
ANCHOR_FILE = DATA / "horizon_static_anchor_checks.json"
ENSEMBLE_WORK_FILE = DATA / "acceleration_simplex_work.json"


def _load_json(path: Path, default: object) -> object:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    temporary.replace(path)


def _parse_indices(specification: str, count: int) -> list[int]:
    if specification.strip().lower() == "all":
        return list(range(count))
    indices = sorted({int(token.strip()) for token in specification.split(",") if token.strip()})
    invalid = [index for index in indices if index < 0 or index >= count]
    if invalid:
        raise ValueError(f"indices outside 0..{count - 1}: {invalid}")
    return indices


def _lbfgs(
    objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
    start: np.ndarray,
    bounds: list[tuple[float, float]],
    *,
    maxiter: int,
    maxfun: int,
    pgtol: float,
    factr: float,
) -> tuple[np.ndarray, float, dict[str, object]]:
    point, value, info = fmin_l_bfgs_b(
        objective,
        np.asarray(start, dtype=float),
        bounds=bounds,
        maxiter=maxiter,
        maxfun=maxfun,
        pgtol=pgtol,
        factr=factr,
        maxls=20,
    )
    return np.asarray(point), float(value), info


def _protocol_on_equal_grid(protocol: object, slices: int) -> np.ndarray:
    relative_boundaries = np.r_[0.0, np.cumsum(protocol.durations) / protocol.horizon]
    midpoints = (np.arange(slices) + 0.5) / slices
    stages = []
    for midpoint in midpoints:
        index = min(
            np.searchsorted(relative_boundaries, midpoint, side="right") - 1,
            len(protocol.durations) - 1,
        )
        stages.append(protocol.stages[index])
    return np.asarray(stages)


def _task_parameters(task: str) -> dict[str, object]:
    if task == "acceleration":
        return {
            "q0": sim.Q_ACCEL,
            "ymin": sim.YMIN_ACCEL,
            "maximize": False,
            "protocol": sim.PROTO_ACCEL,
            "nominal_static": sim.Y_STATIC_ACCEL,
            "seed": 14159,
        }
    if task == "deceleration":
        return {
            "q0": sim.Q_DELAY,
            "ymin": sim.YMIN_DELAY,
            "maximize": True,
            "protocol": sim.PROTO_DELAY,
            "nominal_static": sim.Y_STATIC_DELAY,
            "seed": 27182,
        }
    raise ValueError(f"unknown task: {task}")


def optimize_horizon(task: str, indices: Iterable[int], overwrite: bool) -> None:
    parameters = _task_parameters(task)
    q0 = np.asarray(parameters["q0"])
    ymin = float(parameters["ymin"])
    maximize = bool(parameters["maximize"])
    protocol = parameters["protocol"]
    nominal_static = np.asarray(parameters["nominal_static"])
    seed_base = int(parameters["seed"])
    sign = -1.0 if maximize else 1.0
    grid = HORIZON_GRIDS[task]
    known_timed = _protocol_on_equal_grid(protocol, HORIZON_SLICES)
    work_path = WORK_FILES[task]
    loaded = _load_json(work_path, {})
    if not isinstance(loaded, dict):
        raise ValueError(f"Malformed checkpoint: {work_path}")
    records: dict[int, dict[str, object]] = {int(key): value for key, value in loaded.items()}

    for index in indices:
        if index in records and not overwrite:
            print(f"{task} index {index}: already present; skipping", flush=True)
            continue
        horizon = float(grid[index])
        started = time.time()
        rng = np.random.default_rng(seed_base + index)
        nearest = None
        if records:
            nearest_index = min(records, key=lambda candidate: abs(candidate - index))
            nearest = records[nearest_index]

        def static_objective(control: np.ndarray) -> tuple[float, np.ndarray]:
            value, gradient = sim.static_value_gradient(q0, control, horizon)
            return sign * value, sign * gradient

        static_starts: list[np.ndarray] = []
        if nearest is not None:
            static_starts.append(np.asarray(nearest["static_control"], dtype=float))
        static_starts.extend(
            [nominal_static, np.ones(sim.M), np.full(sim.M, ymin)]
        )
        static_starts.extend(ymin + (1.0 - ymin) * rng.random((5, sim.M)))
        best_static: tuple[np.ndarray, float, dict[str, object]] | None = None
        for start in static_starts:
            candidate = _lbfgs(
                static_objective,
                start,
                [(ymin, 1.0)] * sim.M,
                maxiter=220,
                maxfun=550,
                pgtol=1e-10,
                factr=80,
            )
            if best_static is None or candidate[1] < best_static[1]:
                best_static = candidate
        assert best_static is not None
        static_control = np.clip(best_static[0], ymin, 1.0)
        static_value = sign * best_static[1]

        def timed_objective(flat_control: np.ndarray) -> tuple[float, np.ndarray]:
            return sim.sliced_value_gradient(
                flat_control, q0, horizon, HORIZON_SLICES, maximize
            )

        timed_starts: list[np.ndarray] = []
        if nearest is not None:
            timed_starts.append(np.asarray(nearest["timed_control"], dtype=float))
        timed_starts.extend(
            [
                known_timed,
                np.tile(static_control, (HORIZON_SLICES, 1)),
                np.ones((HORIZON_SLICES, sim.M)),
                np.full((HORIZON_SLICES, sim.M), ymin),
            ]
        )
        if horizon >= 0.75:
            timed_starts.append(
                np.where(rng.random((HORIZON_SLICES, sim.M)) < 0.5, 1.0, ymin)
            )
        best_timed: tuple[np.ndarray, float, dict[str, object]] | None = None
        for start in timed_starts:
            candidate = _lbfgs(
                timed_objective,
                start.ravel(),
                [(ymin, 1.0)] * (HORIZON_SLICES * sim.M),
                maxiter=170,
                maxfun=420,
                pgtol=2e-9,
                factr=160,
            )
            if best_timed is None or candidate[1] < best_timed[1]:
                best_timed = candidate
        assert best_timed is not None
        timed_control = np.clip(
            best_timed[0].reshape(HORIZON_SLICES, sim.M), ymin, 1.0
        )
        timed_value = sign * best_timed[1]
        extreme_control = np.full(sim.M, ymin) if maximize else np.ones(sim.M)
        extreme_value = sim.endpoint_static(q0, extreme_control, horizon)
        record = {
            "T": horizon,
            "timed": float(timed_value),
            "static": float(static_value),
            "extreme": float(extreme_value),
            "gain_static": float(
                timed_value / static_value if maximize else static_value / timed_value
            ),
            "gain_extreme": float(
                timed_value / extreme_value if maximize else extreme_value / timed_value
            ),
            "bound_fraction": float(
                np.mean((timed_control < ymin + 1e-6) | (timed_control > 1.0 - 1e-6))
            ),
            "timed_control": timed_control.tolist(),
            "static_control": static_control.tolist(),
            "seconds": time.time() - started,
            "timed_task": str(best_timed[2].get("task", "")),
            "static_task": str(best_static[2].get("task", "")),
        }
        records[index] = record
        _write_json(work_path, {str(key): records[key] for key in sorted(records)})
        print(
            f"{task} index={index:2d} T={horizon:g} "
            f"gain/static={record['gain_static']:.8g} "
            f"gain/extreme={record['gain_extreme']:.8g} "
            f"bound={record['bound_fraction']:.4f} "
            f"seconds={record['seconds']:.1f}",
            flush=True,
        )


def optimize_static_anchors(overwrite: bool) -> None:
    if ANCHOR_FILE.exists() and not overwrite:
        print(f"{ANCHOR_FILE.name} already exists; use --overwrite to rerun")
        return
    anchors = {
        "acceleration": [1.0, 2.2, 4.0],
        "deceleration": [1.5, 4.0, 8.0],
    }
    output: dict[str, list[dict[str, object]]] = {}
    for task, horizons in anchors.items():
        parameters = _task_parameters(task)
        output[task] = []
        for offset, horizon in enumerate(horizons):
            result = sim.optimize_static(
                np.asarray(parameters["q0"]),
                horizon,
                float(parameters["ymin"]),
                bool(parameters["maximize"]),
                seed=9000 + 100 * (task == "deceleration") + offset,
                random_starts=30,
                run_direct=True,
            )
            output[task].append(
                {
                    "T": horizon,
                    "endpoint": result["endpoint"],
                    "control": result["control"],
                }
            )
            print(task, horizon, result["endpoint"], flush=True)
    _write_json(ANCHOR_FILE, output)


def _headline_exact(task: str) -> dict[str, float]:
    parameters = _task_parameters(task)
    q0 = np.asarray(parameters["q0"])
    maximize = bool(parameters["maximize"])
    protocol = parameters["protocol"]
    static_control = np.asarray(parameters["nominal_static"])
    horizon = float(protocol.horizon)
    timed = sim.chi2(sim.evolve_protocol(q0, protocol))
    static = sim.endpoint_static(q0, static_control, horizon)
    extreme_control = (
        np.full(sim.M, float(parameters["ymin"])) if maximize else np.ones(sim.M)
    )
    extreme = sim.endpoint_static(q0, extreme_control, horizon)
    return {
        "T": horizon,
        "timed": float(timed),
        "static": float(static),
        "extreme": float(extreme),
        "gain_static": float(timed / static if maximize else static / timed),
        "gain_extreme": float(timed / extreme if maximize else extreme / timed),
    }


def finalize_horizon(allow_incomplete: bool) -> None:
    studies: dict[str, object] = {
        "metadata": {
            "timed_slices": HORIZON_SLICES,
            "control_bounds": "[ymin,1] on every edge and slice",
            "propagation": "exact symmetric matrix exponentials",
            "gradient": "exact divided-difference Frechet derivative",
            "optimization": (
                "independent deterministic multistart L-BFGS-B at every horizon; "
                "static controls separately reoptimized"
            ),
            "note": (
                "Values are optimized numerical upper/lower bounds, not "
                "interval-certified global optima."
            ),
            "static_anchor_checks": (
                "DIRECT followed by 30 multistart L-BFGS-B refinements"
            ),
        }
    }
    for task in ("acceleration", "deceleration"):
        raw = _load_json(WORK_FILES[task], {})
        if not isinstance(raw, dict):
            raise ValueError(f"Malformed checkpoint: {WORK_FILES[task]}")
        expected = len(HORIZON_GRIDS[task])
        if len(raw) != expected and not allow_incomplete:
            raise RuntimeError(
                f"{task} checkpoint has {len(raw)}/{expected} records; "
                "run all indices or pass --allow-incomplete"
            )
        records = [raw[key] for key in sorted(raw, key=lambda item: int(item))]
        studies[task] = {"records": records, "headline_exact": _headline_exact(task)}
    anchor_checks = _load_json(ANCHOR_FILE, {})
    if not anchor_checks and not allow_incomplete:
        raise RuntimeError("Static anchor checks are missing; run the anchors command")
    studies["static_anchor_checks"] = anchor_checks
    _write_json(DATA / "horizon_sweep.json", studies)
    print("Wrote data/horizon_sweep.json")


def _ensemble_states() -> np.ndarray:
    return np.random.default_rng(ENSEMBLE_SEED).dirichlet(
        np.ones(sim.N), size=ENSEMBLE_COUNT
    )


def optimize_ensemble(indices: Iterable[int], overwrite: bool) -> None:
    states = _ensemble_states()
    eigenvalues, eigenvectors = np.linalg.eigh(sim.laplacian(np.ones(sim.M)))
    del eigenvalues
    slow_mode = eigenvectors[:, 1]
    known_timed = _protocol_on_equal_grid(sim.PROTO_ACCEL, ENSEMBLE_SLICES)
    loaded = _load_json(ENSEMBLE_WORK_FILE, {})
    if not isinstance(loaded, dict):
        raise ValueError(f"Malformed checkpoint: {ENSEMBLE_WORK_FILE}")
    records: dict[int, dict[str, object]] = {int(key): value for key, value in loaded.items()}

    for index in indices:
        if index in records and not overwrite:
            print(f"ensemble index {index}: already present; skipping", flush=True)
            continue
        probability = states[index]
        q0 = sim.q_from_p(probability)
        rng = np.random.default_rng(ENSEMBLE_SEED + 1000 + index)
        started = time.time()

        def static_objective(control: np.ndarray) -> tuple[float, np.ndarray]:
            return sim.static_value_gradient(q0, control, sim.T_ACCEL)

        static_starts: list[np.ndarray] = [
            np.ones(sim.M),
            sim.Y_STATIC_ACCEL,
            np.full(sim.M, sim.YMIN_ACCEL),
        ]
        static_starts.extend(
            sim.YMIN_ACCEL
            + (1.0 - sim.YMIN_ACCEL) * rng.random((4, sim.M))
        )
        best_static: tuple[np.ndarray, float, dict[str, object]] | None = None
        for start in static_starts:
            candidate = _lbfgs(
                static_objective,
                start,
                [(sim.YMIN_ACCEL, 1.0)] * sim.M,
                maxiter=180,
                maxfun=420,
                pgtol=1e-9,
                factr=120,
            )
            if best_static is None or candidate[1] < best_static[1]:
                best_static = candidate
        assert best_static is not None
        static_control = np.clip(best_static[0], sim.YMIN_ACCEL, 1.0)
        static_value = best_static[1]

        def timed_objective(flat_control: np.ndarray) -> tuple[float, np.ndarray]:
            return sim.sliced_value_gradient(
                flat_control, q0, sim.T_ACCEL, ENSEMBLE_SLICES, False
            )

        timed_starts = [
            np.tile(static_control, (ENSEMBLE_SLICES, 1)),
            np.ones((ENSEMBLE_SLICES, sim.M)),
            known_timed,
            np.where(
                rng.random((ENSEMBLE_SLICES, sim.M)) < 0.5,
                1.0,
                sim.YMIN_ACCEL,
            ),
        ]
        best_timed: tuple[np.ndarray, float, dict[str, object]] | None = None
        for start in timed_starts:
            candidate = _lbfgs(
                timed_objective,
                start.ravel(),
                [(sim.YMIN_ACCEL, 1.0)] * (ENSEMBLE_SLICES * sim.M),
                maxiter=140,
                maxfun=320,
                pgtol=3e-9,
                factr=180,
            )
            if best_timed is None or candidate[1] < best_timed[1]:
                best_timed = candidate
        assert best_timed is not None
        timed_value = best_timed[1]
        slow_fraction = float((slow_mode @ q0) ** 2 / (q0 @ q0))
        record = {
            "index": index,
            "p0": probability.tolist(),
            "slow_fraction": slow_fraction,
            "chi2_initial": float(q0 @ q0),
            "static": float(static_value),
            "timed": float(timed_value),
            "gain_static": float(static_value / timed_value),
            "seconds": time.time() - started,
            "static_control": static_control.tolist(),
            "timed_control": np.clip(
                best_timed[0].reshape(ENSEMBLE_SLICES, sim.M),
                sim.YMIN_ACCEL,
                1.0,
            ).tolist(),
        }
        records[index] = record
        _write_json(
            ENSEMBLE_WORK_FILE,
            {str(key): records[key] for key in sorted(records)},
        )
        print(
            f"ensemble index={index:2d} slow_fraction={slow_fraction:.6g} "
            f"gain/static={record['gain_static']:.8g} "
            f"seconds={record['seconds']:.1f}",
            flush=True,
        )


def finalize_ensemble(allow_incomplete: bool) -> None:
    raw = _load_json(ENSEMBLE_WORK_FILE, {})
    if not isinstance(raw, dict):
        raise ValueError(f"Malformed checkpoint: {ENSEMBLE_WORK_FILE}")
    if len(raw) != ENSEMBLE_COUNT and not allow_incomplete:
        raise RuntimeError(
            f"ensemble checkpoint has {len(raw)}/{ENSEMBLE_COUNT} records; "
            "run all indices or pass --allow-incomplete"
        )
    records = [raw[key] for key in sorted(raw, key=lambda item: int(item))]
    gains = np.asarray([record["gain_static"] for record in records], dtype=float)
    overlaps = np.asarray([record["slow_fraction"] for record in records], dtype=float)
    nominal_slow = float(
        (np.linalg.eigh(sim.laplacian(np.ones(sim.M)))[1][:, 1] @ sim.Q_ACCEL) ** 2
        / sim.chi2(sim.Q_ACCEL)
    )
    nominal_gain = _headline_exact("acceleration")["gain_static"]
    correlation = float(
        np.corrcoef(
            np.log10(np.maximum(overlaps, 1e-300)),
            np.log10(np.maximum(gains, 1e-300)),
        )[0, 1]
    )
    output = {
        "metadata": {
            "seed": ENSEMBLE_SEED,
            "samples": len(records),
            "initial_state_measure": (
                "uniform Dirichlet distribution on the six-state probability simplex"
            ),
            "horizon": sim.T_ACCEL,
            "ymin": sim.YMIN_ACCEL,
            "timed_slices": ENSEMBLE_SLICES,
            "optimization": (
                "static and timed controls independently reoptimized for each initial "
                "state by deterministic multistart L-BFGS-B; the tiled optimized "
                "static control is a timed-control start"
            ),
            "interpretation": (
                "This ensemble tests initial-state typicality for a specified measure; "
                "slow-mode overlap is not a sufficient statistic."
            ),
        },
        "nominal": {
            "slow_fraction": nominal_slow,
            "gain_static_exact": nominal_gain,
        },
        "summary": {
            "gain_quantiles_0_10_25_50_75_90_100": np.quantile(
                gains, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
            ).tolist(),
            "fraction_gain_gt_1p1": float(np.mean(gains > 1.1)),
            "fraction_gain_gt_2": float(np.mean(gains > 2.0)),
            "fraction_gain_gt_7": float(np.mean(gains > 7.0)),
            "count_gain_gt_7": int(np.sum(gains > 7.0)),
            "nominal_gain_percentile_fraction": float(np.mean(gains <= nominal_gain)),
            "log_overlap_log_gain_correlation": correlation,
        },
        "records": records,
    }
    _write_json(DATA / "acceleration_simplex.json", output)
    print("Wrote data/acceleration_simplex.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    horizon = subparsers.add_parser("horizon", help="reoptimize horizon-sweep points")
    horizon.add_argument(
        "--task",
        choices=["acceleration", "deceleration", "both"],
        default="both",
    )
    horizon.add_argument(
        "--indices",
        default="all",
        help="comma-separated zero-based grid indices, or 'all'",
    )
    horizon.add_argument("--overwrite", action="store_true")

    anchors = subparsers.add_parser(
        "anchors", help="rerun DIRECT plus 30-start static anchor checks"
    )
    anchors.add_argument("--overwrite", action="store_true")

    final_horizon = subparsers.add_parser(
        "finalize-horizon", help="assemble data/horizon_sweep.json from checkpoints"
    )
    final_horizon.add_argument("--allow-incomplete", action="store_true")

    ensemble = subparsers.add_parser(
        "ensemble", help="reoptimize acceleration controls for simplex states"
    )
    ensemble.add_argument(
        "--indices",
        default="all",
        help="comma-separated zero-based state indices, or 'all'",
    )
    ensemble.add_argument("--overwrite", action="store_true")

    final_ensemble = subparsers.add_parser(
        "finalize-ensemble",
        help="assemble data/acceleration_simplex.json from checkpoints",
    )
    final_ensemble.add_argument("--allow-incomplete", action="store_true")

    subparsers.add_parser(
        "all", help="run every long optimization, anchor check, and finalization"
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "horizon":
        tasks = (
            ["acceleration", "deceleration"]
            if args.task == "both"
            else [args.task]
        )
        for task in tasks:
            indices = _parse_indices(args.indices, len(HORIZON_GRIDS[task]))
            optimize_horizon(task, indices, args.overwrite)
    elif args.command == "anchors":
        optimize_static_anchors(args.overwrite)
    elif args.command == "finalize-horizon":
        finalize_horizon(args.allow_incomplete)
    elif args.command == "ensemble":
        indices = _parse_indices(args.indices, ENSEMBLE_COUNT)
        optimize_ensemble(indices, args.overwrite)
    elif args.command == "finalize-ensemble":
        finalize_ensemble(args.allow_incomplete)
    elif args.command == "all":
        optimize_horizon("acceleration", range(len(HORIZON_GRIDS["acceleration"])), False)
        optimize_horizon("deceleration", range(len(HORIZON_GRIDS["deceleration"])), False)
        optimize_static_anchors(False)
        finalize_horizon(False)
        optimize_ensemble(range(ENSEMBLE_COUNT), False)
        finalize_ensemble(False)
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
