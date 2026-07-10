"""Diagnostics, publication metrics, robustness data, and cache I/O."""
from __future__ import annotations

import json

import numpy as np
from scipy.linalg import eigh, expm

from fl_dynamics import (
    controls_at_times, effective_rate, endpoint_static, evolve_protocol,
    greedy_edge_scores, protocol_propagator, propagator, sample_protocol,
    sample_static,
)
from fl_gradients import gradient_check, static_kkt
from fl_model import (
    EDGES, E, GBAR, LE, M, N, PI, PROTO_ACCEL, PROTO_DELAY, P_ACCEL, P_DELAY,
    Q_ACCEL, Q_DELAY, SQRT_PI, T_ACCEL, T_DELAY, YMIN_ACCEL, YMIN_DELAY,
    Y_STATIC_ACCEL, Y_STATIC_DELAY, Protocol, chi2, kl_from_q, laplacian,
    p_from_q,
)
from fl_paths import DATADIR, HORIZON_FILE, SIMPLEX_FILE


def modal_geometry_data(q0: np.ndarray, protocol: Protocol, ymin: float,
                        static_control: np.ndarray, maximize: bool,
                        n: int = 801) -> dict[str, np.ndarray]:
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


def switching_scores(q0: np.ndarray, protocol: Protocol, n: int = 501) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kmax = len(protocol.durations)
    boundaries = np.r_[0.0, np.cumsum(protocol.durations)]
    q_bound = [np.asarray(q0, dtype=float).copy()]
    for y, duration in zip(protocol.stages, protocol.durations):
        q_bound.append(propagator(y, duration) @ q_bound[-1])
    eta_bound: list[np.ndarray | None] = [None] * (kmax + 1)
    eta_bound[kmax] = 2.0 * q_bound[kmax]
    for k in range(kmax - 1, -1, -1):
        eta_bound[k] = propagator(protocol.stages[k], protocol.durations[k]) @ eta_bound[k + 1]
    times = np.linspace(0.0, protocol.horizon, n)
    scores = np.empty((M, n))
    controls = np.empty((M, n))
    for m, t in enumerate(times):
        k = min(np.searchsorted(boundaries, t, side="right") - 1, kmax - 1)
        s = t - boundaries[k]
        q = propagator(protocol.stages[k], s) @ q_bound[k]
        eta = propagator(protocol.stages[k], protocol.durations[k] - s) @ eta_bound[k + 1]
        scores[:, m] = np.einsum("i,eij,j->e", eta, LE, q, optimize=True)
        controls[:, m] = protocol.stages[k]
    return times, scores, controls


def pmp_consistency(q0: np.ndarray, protocol: Protocol, ymin: float,
                    maximize: bool, samples_per_stage: int = 500) -> dict[str, object]:
    kmax = len(protocol.durations)
    q_bound = [np.asarray(q0, dtype=float).copy()]
    for y, duration in zip(protocol.stages, protocol.durations):
        q_bound.append(propagator(y, duration) @ q_bound[-1])
    eta_bound: list[np.ndarray | None] = [None] * (kmax + 1)
    eta_bound[kmax] = 2.0 * q_bound[kmax]
    for k in range(kmax - 1, -1, -1):
        eta_bound[k] = propagator(protocol.stages[k], protocol.durations[k]) @ eta_bound[k + 1]
    margins = []
    raw = []
    for k, (y, duration) in enumerate(zip(protocol.stages, protocol.durations)):
        for s in np.linspace(0.001 * duration, 0.999 * duration, samples_per_stage):
            q = propagator(y, s) @ q_bound[k]
            eta = propagator(y, duration - s) @ eta_bound[k + 1]
            score = np.einsum("i,eij,j->e", eta, LE, q, optimize=True)
            side = np.where(y > 0.5 * (1.0 + ymin), 1.0, -1.0)
            margins.append(-side * score if maximize else side * score)
            raw.append(score)
    margins_a = np.asarray(margins)
    raw_a = np.asarray(raw)
    scale = float(np.max(np.abs(raw_a)))
    normalized = margins_a / max(scale, 1e-300)
    return {
        "score_scale": scale,
        "minimum_normalized_margin": float(np.min(normalized)),
        "violation_fraction_at_1e-6": float(np.mean(normalized < -1e-6)),
        "per_edge_minimum_normalized_margin": np.min(normalized, axis=0).tolist(),
    }


def endpoint_metrics() -> dict[str, object]:
    evals, evecs = eigh(laplacian(np.ones(M)), check_finite=False)
    u1 = evecs[:, 1]
    comm = np.array([[np.linalg.norm(LE[e] @ LE[f] - LE[f] @ LE[e], 2)
                      for f in range(M)] for e in range(M)])

    # Static Loewner-order witness for the slowing problem.
    projector = np.eye(N) - np.outer(SQRT_PI, SQRT_PI)
    witness = projector @ (
        expm(-2.0 * laplacian(Y_STATIC_DELAY) * T_DELAY)
        - expm(-2.0 * laplacian(np.full(M, YMIN_DELAY)) * T_DELAY)
    ) @ projector
    witness_evals, witness_evecs = eigh(witness, check_finite=False)
    witness_q = witness_evecs[:, -1]
    witness_q -= SQRT_PI * np.dot(SQRT_PI, witness_q)
    witness_q /= np.linalg.norm(witness_q)

    out: dict[str, object] = {
        "energies": E.tolist(),
        "edges_zero_based": EDGES.tolist(),
        "equilibrium": PI.tolist(),
        "maximal_conductances": GBAR.tolist(),
        "all_open_spectrum": evals.tolist(),
        "gradient_check": gradient_check(),
        "commutators": {
            "maximum_spectral_norm": float(np.max(comm)),
            "nonzero_unordered_pairs": int(np.sum(np.triu(comm > 1e-12, 1))),
        },
        "static_loewner_witness": {
            "largest_eigenvalue": float(witness_evals[-1]),
            "unit_residual": witness_q.tolist(),
            "static_minus_all_high_quadratic_form": float(witness_q @ witness @ witness_q),
        },
        "delay_initial_slow_overlap": {
            "amplitude": float(u1 @ Q_DELAY),
            "fraction": float((u1 @ Q_DELAY) ** 2 / chi2(Q_DELAY)),
        },
    }
    cases = [
        ("acceleration", Q_ACCEL, PROTO_ACCEL, YMIN_ACCEL, Y_STATIC_ACCEL, T_ACCEL, False),
        ("deceleration", Q_DELAY, PROTO_DELAY, YMIN_DELAY, Y_STATIC_DELAY, T_DELAY, True),
    ]
    for name, q0, proto, ymin, ystatic, horizon, maximize in cases:
        q_gate = evolve_protocol(q0, proto)
        y_extreme = np.full(M, ymin) if maximize else np.ones(M)
        q_extreme = propagator(y_extreme, horizon) @ q0
        q_static = propagator(ystatic, horizon) @ q0
        slow = lambda q: float(np.dot(u1, q) ** 2)
        gains = ({
            "gated_over_extreme": chi2(q_gate) / chi2(q_extreme),
            "gated_over_static": chi2(q_gate) / chi2(q_static),
        } if maximize else {
            "extreme_over_gated": chi2(q_extreme) / chi2(q_gate),
            "static_over_gated": chi2(q_static) / chi2(q_gate),
        })

        times, qs = sample_protocol(q0, proto, n=1201)
        controls = controls_at_times(proto, times)
        local_ratios = np.array([
            effective_rate(q, y) / max(effective_rate(q, y_extreme), 1e-300)
            for q, y in zip(qs, controls)
        ])
        chi_min, kl_min = np.inf, np.inf
        for q in qs:
            chi_scores, kl_scores = greedy_edge_scores(q)
            chi_min = min(chi_min, float(np.min(chi_scores)))
            kl_min = min(kl_min, float(np.min(kl_scores)))

        # Detect edges whose control reverses direction at least twice.
        nonmonotone_edges: list[int] = []
        for e in range(M):
            d = np.diff(proto.stages[:, e])
            nz = np.sign(d[np.abs(d) > 1e-12])
            if len(nz) >= 2 and np.any(nz[1:] * nz[:-1] < 0):
                nonmonotone_edges.append(e + 1)
        closed_edges = [e + 1 for e in range(M) if np.any(proto.stages[:, e] < 1.0 - 1e-12)]
        opened_edges = [e + 1 for e in range(M) if np.any(proto.stages[:, e] > ymin + 1e-12)]

        out[name] = {
            "p0": p_from_q(q0).tolist(),
            "ymin": ymin,
            "horizon": horizon,
            "chi2_initial": chi2(q0),
            "chi2_extreme": chi2(q_extreme),
            "chi2_static": chi2(q_static),
            "chi2_gated": chi2(q_gate),
            "kl_extreme": kl_from_q(q_extreme),
            "kl_static": kl_from_q(q_static),
            "kl_gated": kl_from_q(q_gate),
            "slow_weight_extreme": slow(q_extreme),
            "slow_weight_static": slow(q_static),
            "slow_weight_gated": slow(q_gate),
            "gains": {k: float(v) for k, v in gains.items()},
            "local_greedy_diagnostics": {
                "minimum_chi2_edge_score": chi_min,
                "minimum_kl_edge_score": kl_min,
                "minimum_actual_to_greedy_rate_ratio": float(np.min(local_ratios)),
                "maximum_actual_to_greedy_rate_ratio": float(np.max(local_ratios)),
            },
            "counter_gating": {
                "nonmonotone_edges_one_based": nonmonotone_edges,
                "edges_ever_closed_one_based": closed_edges,
                "edges_ever_open_one_based": opened_edges,
                "slow_mode_edge_couplings": [float(np.sqrt(GBAR[e]) * (u1 @ (
                    np.eye(N)[EDGES[e, 0]] / SQRT_PI[EDGES[e, 0]]
                    - np.eye(N)[EDGES[e, 1]] / SQRT_PI[EDGES[e, 1]]
                ))) for e in range(M)],
            },
            "pmp_consistency": pmp_consistency(q0, proto, ymin, maximize),
            "static_kkt": static_kkt(q0, ystatic, horizon, ymin, maximize),
            "static_control": ystatic.tolist(),
            "stages": proto.stages.tolist(),
            "durations": proto.durations.tolist(),
        }
    return out


def robustness_data(seed: int = 20260622, samples: int = 300) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    static_acc = propagator(Y_STATIC_ACCEL, T_ACCEL)
    static_dec = propagator(Y_STATIC_DELAY, T_DELAY)
    gate_acc = protocol_propagator(PROTO_ACCEL)
    gate_dec = protocol_propagator(PROTO_DELAY)

    eps_grid = np.array([0.0, 0.005, 0.01, 0.02, 0.05, 0.10])
    acc_q = np.empty((len(eps_grid), 3))
    dec_q = np.empty((len(eps_grid), 3))
    for n_eps, eps in enumerate(eps_grid):
        ga, gd = [], []
        for _ in range(samples):
            if eps == 0:
                pA, pD = P_ACCEL, P_DELAY
            else:
                pA = (1.0 - eps) * P_ACCEL + eps * rng.dirichlet(np.ones(N))
                pD = (1.0 - eps) * P_DELAY + eps * rng.dirichlet(np.ones(N))
            qA = (pA - PI) / SQRT_PI
            qD = (pD - PI) / SQRT_PI
            ga.append(chi2(static_acc @ qA) / chi2(gate_acc @ qA))
            gd.append(chi2(gate_dec @ qD) / chi2(static_dec @ qD))
        acc_q[n_eps] = np.quantile(ga, [0.05, 0.50, 0.95])
        dec_q[n_eps] = np.quantile(gd, [0.05, 0.50, 0.95])

    jitter_grid = np.array([0.0, 0.02, 0.05, 0.10, 0.20])
    acc_j = np.empty((len(jitter_grid), 3))
    dec_j = np.empty((len(jitter_grid), 3))
    for n_sig, sig in enumerate(jitter_grid):
        ga, gd = [], []
        for _ in range(samples):
            da = PROTO_ACCEL.durations * np.exp(sig * rng.normal(size=len(PROTO_ACCEL.durations)))
            da *= T_ACCEL / da.sum()
            dd = PROTO_DELAY.durations * np.exp(sig * rng.normal(size=len(PROTO_DELAY.durations)))
            dd *= T_DELAY / dd.sum()
            qa = evolve_protocol(Q_ACCEL, Protocol(PROTO_ACCEL.stages, da))
            qd = evolve_protocol(Q_DELAY, Protocol(PROTO_DELAY.stages, dd))
            ga.append(endpoint_static(Q_ACCEL, Y_STATIC_ACCEL, T_ACCEL) / chi2(qa))
            gd.append(chi2(qd) / endpoint_static(Q_DELAY, Y_STATIC_DELAY, T_DELAY))
        acc_j[n_sig] = np.quantile(ga, [0.05, 0.50, 0.95])
        dec_j[n_sig] = np.quantile(gd, [0.05, 0.50, 0.95])
    return {
        "eps_grid": eps_grid,
        "acc_initial_quantiles": acc_q,
        "dec_initial_quantiles": dec_q,
        "jitter_grid": jitter_grid,
        "acc_jitter_quantiles": acc_j,
        "dec_jitter_quantiles": dec_j,
    }


def load_cached_studies() -> tuple[dict[str, object], dict[str, object]]:
    """Load the independently reoptimized horizon and initial-state studies."""
    with HORIZON_FILE.open("r", encoding="utf-8") as fh:
        horizon = json.load(fh)
    with SIMPLEX_FILE.open("r", encoding="utf-8") as fh:
        simplex = json.load(fh)
    return horizon, simplex


def save_data(metrics: dict[str, object], robust: dict[str, np.ndarray]) -> None:
    DATADIR.mkdir(parents=True, exist_ok=True)
    with (DATADIR / "results.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    acc_modal = modal_geometry_data(Q_ACCEL, PROTO_ACCEL, YMIN_ACCEL,
                                    Y_STATIC_ACCEL, maximize=False, n=1001)
    dec_modal = modal_geometry_data(Q_DELAY, PROTO_DELAY, YMIN_DELAY,
                                    Y_STATIC_DELAY, maximize=True, n=1001)
    modal_arrays = {f"modal_acc_{k}": v for k, v in acc_modal.items()}
    modal_arrays.update({f"modal_dec_{k}": v for k, v in dec_modal.items()})
    np.savez(
        DATADIR / "verified_protocols.npz",
        E=E, edges=EDGES, pi=PI, gbar=GBAR, edge_laplacians=LE,
        p_accel=P_ACCEL, q_accel=Q_ACCEL, ymin_accel=YMIN_ACCEL, T_accel=T_ACCEL,
        static_accel=Y_STATIC_ACCEL, stages_accel=PROTO_ACCEL.stages,
        durations_accel=PROTO_ACCEL.durations,
        p_delay=P_DELAY, q_delay=Q_DELAY, ymin_delay=YMIN_DELAY, T_delay=T_DELAY,
        static_delay=Y_STATIC_DELAY, stages_delay=PROTO_DELAY.stages,
        durations_delay=PROTO_DELAY.durations,
        **robust, **modal_arrays,
    )
