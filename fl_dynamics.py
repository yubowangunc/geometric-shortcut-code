"""Exact propagation and trajectory sampling utilities."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh, expm

from fl_model import (
    EDGES, GBAR, M, N, PI, Protocol, SQRT_PI, chi2, kl_from_q, laplacian,
    p_from_q,
)


def propagator(y: np.ndarray, duration: float) -> np.ndarray:
    return expm(-laplacian(y) * float(duration))


def protocol_propagator(protocol: Protocol) -> np.ndarray:
    out = np.eye(N)
    for y, duration in zip(protocol.stages, protocol.durations):
        out = propagator(y, duration) @ out
    return out


def evolve_protocol(q0: np.ndarray, protocol: Protocol) -> np.ndarray:
    return protocol_propagator(protocol) @ np.asarray(q0, dtype=float)


def endpoint_static(q0: np.ndarray, y: np.ndarray, horizon: float) -> float:
    return chi2(propagator(y, horizon) @ q0)


def sample_protocol(q0: np.ndarray, protocol: Protocol, n: int = 601) -> tuple[np.ndarray, np.ndarray]:
    times = np.linspace(0.0, protocol.horizon, n)
    boundaries = np.r_[0.0, np.cumsum(protocol.durations)]
    q_bound = [np.asarray(q0, dtype=float).copy()]
    for y, duration in zip(protocol.stages, protocol.durations):
        q_bound.append(propagator(y, duration) @ q_bound[-1])
    qs = np.empty((n, N))
    for m, t in enumerate(times):
        k = min(np.searchsorted(boundaries, t, side="right") - 1, len(protocol.durations) - 1)
        qs[m] = propagator(protocol.stages[k], t - boundaries[k]) @ q_bound[k]
    return times, qs


def sample_static(q0: np.ndarray, y: np.ndarray, horizon: float, n: int = 601) -> tuple[np.ndarray, np.ndarray]:
    times = np.linspace(0.0, horizon, n)
    evals, evecs = eigh(laplacian(y), check_finite=False)
    coeff = evecs.T @ q0
    qs = np.array([evecs @ (np.exp(-evals * t) * coeff) for t in times])
    return times, qs


def controls_at_times(protocol: Protocol, times: np.ndarray) -> np.ndarray:
    """Return the piecewise-constant edge controls sampled at ``times``."""
    boundaries = np.r_[0.0, np.cumsum(protocol.durations)]
    out = np.empty((len(times), M))
    for n, t in enumerate(times):
        k = min(np.searchsorted(boundaries, t, side="right") - 1,
                len(protocol.durations) - 1)
        out[n] = protocol.stages[k]
    return out


def effective_rate(q: np.ndarray, y: np.ndarray) -> float:
    norm = chi2(q)
    if norm <= 0.0:
        return 0.0
    return float(q @ laplacian(y) @ q / norm)


def greedy_edge_scores(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gradients of instantaneous chi2 and KL decay with respect to gate aperture."""
    p = np.clip(p_from_q(q), 1e-300, None)
    x = p / PI
    dx = np.array([x[i] - x[j] for i, j in EDGES])
    chi_scores = GBAR * dx**2
    kl_scores = GBAR * dx * np.array([np.log(x[i]) - np.log(x[j]) for i, j in EDGES])
    return chi_scores, kl_scores
