#!/usr/bin/env python3
"""Refine fixed bang-bang stage durations by PMP switching conditions.

This script makes the PMP part constructive for the headline stage patterns.
It keeps the stage order from ``simulate.py`` fixed, treats the stage durations
as shooting variables, and solves the Hamiltonian-continuity equations at the
switching times.  It is therefore a local PMP refinement, not a global search
over all possible switching structures.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "tmp" / "matplotlib"))

import simulate as sim

DATA = ROOT / "data"


def task_inputs(name: str) -> tuple[np.ndarray, sim.Protocol, float, bool]:
    if name == "acceleration":
        return sim.Q_ACCEL, sim.PROTO_ACCEL, sim.T_ACCEL, False
    if name == "deceleration":
        return sim.Q_DELAY, sim.PROTO_DELAY, sim.T_DELAY, True
    raise ValueError(f"unknown task: {name}")


def durations_to_logits(durations: np.ndarray) -> np.ndarray:
    durations = np.asarray(durations, dtype=float)
    return np.log(durations[:-1] / durations[-1])


def logits_to_durations(logits: np.ndarray, horizon: float) -> np.ndarray:
    logits = np.asarray(logits, dtype=float)
    shifted = np.r_[logits, 0.0]
    shifted -= np.max(shifted)
    weights = np.exp(shifted)
    return horizon * weights / np.sum(weights)


def boundary_states(
    q0: np.ndarray, stages: np.ndarray, durations: np.ndarray
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    q_bound = [np.asarray(q0, dtype=float).copy()]
    for y, duration in zip(stages, durations):
        q_bound.append(sim.propagator(y, duration) @ q_bound[-1])

    eta_bound: list[np.ndarray | None] = [None] * (len(durations) + 1)
    eta_bound[-1] = 2.0 * q_bound[-1]
    for k in range(len(durations) - 1, -1, -1):
        eta_bound[k] = sim.propagator(stages[k], durations[k]) @ eta_bound[k + 1]
    return q_bound, [np.asarray(eta) for eta in eta_bound]


def switching_residuals(
    q0: np.ndarray, stages: np.ndarray, durations: np.ndarray
) -> np.ndarray:
    q_bound, eta_bound = boundary_states(q0, stages, durations)
    residuals = []
    for k in range(len(durations) - 1):
        q = q_bound[k + 1]
        eta = eta_bound[k + 1]
        score = np.einsum("i,eij,j->e", eta, sim.LE, q, optimize=True)
        delta_y = stages[k + 1] - stages[k]
        residuals.append(float(delta_y @ score))
    return np.asarray(residuals)


def switch_report(
    q0: np.ndarray, stages: np.ndarray, durations: np.ndarray
) -> list[dict[str, object]]:
    q_bound, eta_bound = boundary_states(q0, stages, durations)
    out = []
    switch_times = np.cumsum(durations)[:-1]
    for k, switch_time in enumerate(switch_times):
        q = q_bound[k + 1]
        eta = eta_bound[k + 1]
        score = np.einsum("i,eij,j->e", eta, sim.LE, q, optimize=True)
        delta_y = stages[k + 1] - stages[k]
        changed = np.flatnonzero(np.abs(delta_y) > 1e-12)
        out.append(
            {
                "switch_index": k,
                "time": float(switch_time),
                "changed_edges_one_based": (changed + 1).tolist(),
                "hamiltonian_jump": float(delta_y @ score),
                "changed_edge_scores": {
                    str(edge + 1): float(score[edge]) for edge in changed
                },
            }
        )
    return out


def endpoint(q0: np.ndarray, stages: np.ndarray, durations: np.ndarray) -> float:
    protocol = sim.Protocol(stages=np.asarray(stages), durations=np.asarray(durations))
    return sim.chi2(sim.evolve_protocol(q0, protocol))


def perturb_durations(
    durations: np.ndarray, horizon: float, scale: float, seed: int
) -> np.ndarray:
    if scale <= 0.0:
        return np.asarray(durations, dtype=float).copy()
    rng = np.random.default_rng(seed)
    perturbed = np.asarray(durations, dtype=float) * np.exp(
        scale * rng.normal(size=len(durations))
    )
    return horizon * perturbed / np.sum(perturbed)


def refine_task(name: str, perturb: float, seed: int) -> dict[str, object]:
    q0, protocol, horizon, maximize = task_inputs(name)
    stages = np.asarray(protocol.stages, dtype=float)
    base_durations = np.asarray(protocol.durations, dtype=float)
    initial_durations = perturb_durations(base_durations, horizon, perturb, seed)

    def residual_from_logits(logits: np.ndarray) -> np.ndarray:
        durations = logits_to_durations(logits, horizon)
        return switching_residuals(q0, stages, durations)

    initial_logits = durations_to_logits(initial_durations)
    initial_residual = residual_from_logits(initial_logits)
    result = least_squares(
        residual_from_logits,
        initial_logits,
        xtol=1e-13,
        ftol=1e-13,
        gtol=1e-13,
        max_nfev=2000,
    )
    refined_durations = logits_to_durations(result.x, horizon)
    refined_residual = switching_residuals(q0, stages, refined_durations)
    refined_protocol = sim.Protocol(stages=stages, durations=refined_durations)
    pmp = sim.pmp_consistency(q0, refined_protocol, sim.YMIN_ACCEL if name == "acceleration" else sim.YMIN_DELAY, maximize)

    return {
        "task": name,
        "method": (
            "Fixed stage order; solve PMP Hamiltonian-jump residuals at "
            "switching times by least-squares shooting in positive durations."
        ),
        "horizon": horizon,
        "initial_source": "headline protocol durations with optional log-normal perturbation",
        "perturbation_scale": perturb,
        "base_durations": base_durations.tolist(),
        "initial_durations": initial_durations.tolist(),
        "refined_durations": refined_durations.tolist(),
        "base_endpoint_chi2": endpoint(q0, stages, base_durations),
        "initial_endpoint_chi2": endpoint(q0, stages, initial_durations),
        "refined_endpoint_chi2": endpoint(q0, stages, refined_durations),
        "initial_residuals": initial_residual.tolist(),
        "refined_residuals": refined_residual.tolist(),
        "initial_residual_norm": float(np.linalg.norm(initial_residual)),
        "refined_residual_norm": float(np.linalg.norm(refined_residual)),
        "switches": switch_report(q0, stages, refined_durations),
        "pmp_consistency": pmp,
        "least_squares": {
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "nfev": int(result.nfev),
            "cost": float(result.cost),
            "optimality": float(result.optimality),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=["acceleration", "deceleration", "both"],
        default="both",
    )
    parser.add_argument(
        "--perturb",
        type=float,
        default=0.03,
        help="log-normal perturbation applied to the headline durations before shooting",
    )
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA / "pmp_shooting_refinement.json",
    )
    args = parser.parse_args()

    tasks = ["acceleration", "deceleration"] if args.task == "both" else [args.task]
    output = {
        "description": (
            "Local PMP shooting refinement of the headline bang-bang stage "
            "orders.  The stage order is fixed; only durations are solved."
        ),
        "tasks": {
            task: refine_task(task, args.perturb, args.seed + index)
            for index, task in enumerate(tasks)
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
