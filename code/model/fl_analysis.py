"""Diagnostics along a protocol: slow-mode fraction, same-state rate ratio, switching scores."""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

from .fl_dynamics import (
    controls_at_times,
    effective_rate,
    propagator,
    sample_protocol,
    sample_static,
)
from .fl_kl_control import kl_value_gradient
from .fl_model import LE, M, Protocol, laplacian


def modal_geometry_data(
    q0: np.ndarray,
    protocol: Protocol,
    ymin: float,
    static_control: np.ndarray,
    maximize: bool,
    n: int = 801,
) -> dict[str, np.ndarray]:
    """Time-resolved slow-mode weights and local-rate sacrifice for one task."""
    evals, evecs = eigh(laplacian(np.ones(M)), check_finite=False)
    del evals
    u1 = evecs[:, 1]
    times, q_gate = sample_protocol(q0, protocol, n=n)
    controls = controls_at_times(protocol, times)
    extreme = np.full(M, ymin) if maximize else np.ones(M)
    _, q_extreme = sample_static(q0, extreme, protocol.horizon, n=n)
    _, q_static = sample_static(q0, static_control, protocol.horizon, n=n)

    def slow_fraction(qs: np.ndarray) -> np.ndarray:
        numer = (qs @ u1) ** 2
        denom = np.einsum("ij,ij->i", qs, qs)
        return numer / np.maximum(denom, 1e-300)

    actual = np.array([effective_rate(q, y) for q, y in zip(q_gate, controls)])
    greedy = np.array([effective_rate(q, extreme) for q in q_gate])
    return {
        "times": times,
        "slow_gated": slow_fraction(q_gate),
        "slow_extreme": slow_fraction(q_extreme),
        "slow_static": slow_fraction(q_static),
        "actual_rate": actual,
        "greedy_rate_same_state": greedy,
        "rate_ratio": actual / np.maximum(greedy, 1e-300),
    }


def switching_scores(
    q0: np.ndarray, protocol: Protocol, n: int = 501, *, use_kl: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate edge switching scores for either terminal objective."""
    kmax = len(protocol.durations)
    boundaries = np.r_[0.0, np.cumsum(protocol.durations)]
    q_bound = [np.asarray(q0, dtype=float).copy()]
    for y, duration in zip(protocol.stages, protocol.durations):
        q_bound.append(propagator(y, duration) @ q_bound[-1])
    eta_bound: list[np.ndarray | None] = [None] * (kmax + 1)
    terminal = q_bound[kmax]
    eta_bound[kmax] = kl_value_gradient(terminal)[1] if use_kl else 2.0 * terminal
    for k in range(kmax - 1, -1, -1):
        eta_bound[k] = (
            propagator(protocol.stages[k], protocol.durations[k]) @ eta_bound[k + 1]
        )
    times = np.linspace(0.0, protocol.horizon, n)
    scores = np.empty((M, n))
    controls = np.empty((M, n))
    for m, t in enumerate(times):
        k = min(np.searchsorted(boundaries, t, side="right") - 1, kmax - 1)
        s = t - boundaries[k]
        q = propagator(protocol.stages[k], s) @ q_bound[k]
        eta = (
            propagator(protocol.stages[k], protocol.durations[k] - s) @ eta_bound[k + 1]
        )
        scores[:, m] = np.einsum("i,eij,j->e", eta, LE, q, optimize=True)
        controls[:, m] = protocol.stages[k]
    return times, scores, controls
