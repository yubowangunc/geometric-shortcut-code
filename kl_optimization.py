#!/usr/bin/env python3
"""Direct terminal relative-entropy (D_KL) optimization for both tasks.

The Letter reports that optimizing the terminal relative entropy
D_KL[p(T) || pi] *directly* -- rather than chi^2 -- reproduces the same
festina lente phenomenon.  This script makes that claim reproducible.  It
reuses the exact six-state model, propagators, and Frechet machinery of
``simulate.py`` and adds:

* an exact terminal-D_KL value-and-gradient for static and piecewise controls
  (the relative-entropy gradient in q-coordinates is
  d D_KL / d q_k = sqrt(pi_k) * (ln(p_k/pi_k) + 1), back-propagated through the
  exact slice Frechet derivatives), validated by finite differences;
* a KL-optimal static baseline (DIRECT + multistart L-BFGS-B);
* a KL-optimal timed control (multistart L-BFGS-B over equal-duration slices,
  warm-started with the chi^2-optimal protocol of the Letter);
* the terminal D_KL attained by the chi^2-optimal protocol, to show the two
  objectives agree to within a few percent.

Acceleration minimizes the terminal D_KL; delay maximizes it.  Results are
written to ``data/kl_optimization.json``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import direct, minimize

import simulate as S

ROOT = Path(__file__).resolve().parent
DATADIR = ROOT / "data"
SLICES = 10


# --- exact terminal-D_KL value and gradient (reusing S.frechet_slice) ---
def kl_grad_q(qT: np.ndarray) -> np.ndarray:
    """Gradient of D_KL[p(q)||pi] with respect to q (p = pi + sqrt(pi)*q)."""
    p = np.clip(S.p_from_q(qT), 1e-300, None)
    return S.SQRT_PI * (np.log(p / S.PI) + 1.0)


def kl_static_value_grad(q0, y, horizon, maximize=False):
    pmat, dqs = S.frechet_slice(np.asarray(y, float), horizon, q0)
    qT = pmat @ q0
    sign = -1.0 if maximize else 1.0
    val = sign * S.kl_from_q(qT)
    grad = sign * (dqs @ kl_grad_q(qT))
    return val, grad


def kl_sliced_value_grad(flat_y, q0, horizon, slices, maximize=False):
    controls = np.asarray(flat_y, float).reshape(slices, S.M)
    dt = horizon / slices
    qs = [np.asarray(q0, float).copy()]
    props, local_dq = [], []
    for y in controls:
        pmat, dq = S.frechet_slice(y, dt, qs[-1])
        props.append(pmat)
        local_dq.append(dq)
        qs.append(pmat @ qs[-1])
    sign = -1.0 if maximize else 1.0
    val = sign * S.kl_from_q(qs[-1])
    adj = sign * kl_grad_q(qs[-1])
    grad = np.empty((slices, S.M))
    for k in range(slices - 1, -1, -1):
        grad[k] = local_dq[k] @ adj
        adj = props[k].T @ adj
    return val, grad.ravel()


def fd_gradient_check(seed=11):
    rng = np.random.default_rng(seed)
    y = 0.15 + 0.8 * rng.random(S.M)
    p = rng.random(S.N) + 0.15           # a valid positive distribution near pi
    p /= p.sum()
    q = S.q_from_p(p)                     # physical residual: p(t) stays positive
    dt = 0.41
    val, ana = kl_static_value_grad(q, y, dt)
    eps = 2e-7
    fin = np.empty(S.M)
    for e in range(S.M):
        yp, ym = y.copy(), y.copy()
        yp[e] += eps
        ym[e] -= eps
        vp = S.kl_from_q(S.propagator(yp, dt) @ q)
        vm = S.kl_from_q(S.propagator(ym, dt) @ q)
        fin[e] = (vp - vm) / (2 * eps)
    return float(np.max(np.abs(ana - fin) / np.maximum(1e-12, np.abs(fin))))


# --- optimizers ---
def optimize_static_kl(q0, horizon, ymin, maximize, seed=2026, starts=80):
    rng = np.random.default_rng(seed)
    bounds = [(ymin, 1.0)] * S.M
    fg = lambda y: kl_static_value_grad(q0, y, horizon, maximize)
    init = [np.full(S.M, ymin), np.ones(S.M)]
    res_d = direct(lambda y: fg(y)[0], bounds, maxfun=12000,
                   locally_biased=True, f_min_rtol=1e-9)
    init.append(np.asarray(res_d.x))
    init.extend(ymin + (1.0 - ymin) * rng.random((starts, S.M)))
    best = None
    for s in init:
        r = minimize(fg, s, jac=True, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": 1500, "ftol": 1e-15, "gtol": 1e-10, "maxls": 60})
        if best is None or r.fun < best.fun:
            best = r
    y = best.x
    return y, S.kl_from_q(S.propagator(y, horizon) @ q0)


def optimize_sliced_kl(q0, horizon, ymin, slices, maximize, warm, seed=7, starts=24):
    rng = np.random.default_rng(seed)
    bounds = [(ymin, 1.0)] * (slices * S.M)
    fg = lambda f: kl_sliced_value_grad(f, q0, horizon, slices, maximize)
    # warm start: sample the chi^2-optimal protocol onto slice midpoints
    dt = horizon / slices
    mids = (np.arange(slices) + 0.5) * dt
    warm_flat = S.controls_at_times(warm, mids).ravel()
    init = [warm_flat, np.full(slices * S.M, ymin), np.ones(slices * S.M)]
    init.extend(ymin + (1.0 - ymin) * rng.random((starts, slices * S.M)))
    best = None
    for s in init:
        r = minimize(fg, s, jac=True, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-10, "maxls": 60})
        if best is None or r.fun < best.fun:
            best = r
    controls = best.x.reshape(slices, S.M)
    q = q0.copy()
    for y in controls:
        q = S.propagator(y, dt) @ q
    return controls, S.kl_from_q(q)


def run_task(name, q0, horizon, ymin, extreme_y, chi2_proto, maximize):
    extreme_kl = S.kl_from_q(S.propagator(extreme_y, horizon) @ q0)
    y_static, static_kl = optimize_static_kl(q0, horizon, ymin, maximize)
    controls, timed_kl = optimize_sliced_kl(q0, horizon, ymin, SLICES, maximize, chi2_proto)
    chi2_proto_kl = S.kl_from_q(S.evolve_protocol(q0, chi2_proto))
    if maximize:   # delay: larger D_KL is better
        gain_extreme = timed_kl / extreme_kl
        gain_static = timed_kl / static_kl
        proto_ratio = chi2_proto_kl / timed_kl   # how close chi2-proto is to KL-opt
    else:          # acceleration: smaller D_KL is better
        gain_extreme = extreme_kl / timed_kl
        gain_static = static_kl / timed_kl
        proto_ratio = chi2_proto_kl / timed_kl
    return {
        "task": name,
        "objective": "maximize D_KL[p(T)||pi]" if maximize else "minimize D_KL[p(T)||pi]",
        "ymin": ymin, "T": horizon, "slices": SLICES,
        "extreme_label": "all-high" if maximize else "all-open",
        "kl_extreme": extreme_kl,
        "kl_static_KLopt": static_kl,
        "kl_timed_KLopt": timed_kl,
        "kl_chi2_optimal_protocol": chi2_proto_kl,
        "gain_timed_over_extreme": gain_extreme,
        "gain_timed_over_static": gain_static,
        "chi2protocol_to_KLopt_ratio": proto_ratio,
        "y_static_KLopt": y_static.tolist(),
        "timed_KLopt_stages": controls.tolist(),
    }


def main():
    grad_rel_err = fd_gradient_check()
    accel = run_task("acceleration", S.Q_ACCEL, S.T_ACCEL, S.YMIN_ACCEL,
                     np.ones(S.M), S.PROTO_ACCEL, maximize=False)
    delay = run_task("delay", S.Q_DELAY, S.T_DELAY, S.YMIN_DELAY,
                     np.full(S.M, S.YMIN_DELAY), S.PROTO_DELAY, maximize=True)
    out = {
        "description": "Direct terminal-D_KL optimization; exact six-state model.",
        "kl_gradient_max_relative_error": grad_rel_err,
        "acceleration": accel,
        "delay": delay,
    }
    DATADIR.mkdir(exist_ok=True)
    (DATADIR / "kl_optimization.json").write_text(json.dumps(out, indent=2))

    print(f"KL gradient finite-difference max rel. error: {grad_rel_err:.2e}\n")
    for r in (accel, delay):
        print(f"[{r['task']}]  objective: {r['objective']}")
        print(f"  {r['extreme_label']:9s} D_KL = {r['kl_extreme']:.6e}")
        print(f"  KL-opt static  D_KL = {r['kl_static_KLopt']:.6e}")
        print(f"  KL-opt timed   D_KL = {r['kl_timed_KLopt']:.6e}")
        print(f"  chi2-opt proto D_KL = {r['kl_chi2_optimal_protocol']:.6e}")
        print(f"  gain timed vs {r['extreme_label']}: {r['gain_timed_over_extreme']:.2f}x"
              f"   vs KL-static: {r['gain_timed_over_static']:.2f}x")
        print(f"  chi2-optimal protocol within "
              f"{abs(1-r['chi2protocol_to_KLopt_ratio'])*100:.1f}% of the KL optimum\n")


if __name__ == "__main__":
    main()
