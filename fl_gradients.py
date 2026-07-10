"""Exact endpoint gradients and continuous-control optimizers."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import direct, minimize

from fl_dynamics import endpoint_static
from fl_model import LE, M, N, SQRT_PI, chi2, laplacian


def frechet_slice(y: np.ndarray, duration: float, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return P=exp[-L(y)dt] and (dP/dy_e)q for every edge exactly."""
    evals, vecs = eigh(laplacian(y), check_finite=False)
    a = -duration * evals
    d = np.exp(a)
    pmat = (vecs * d) @ vecs.T
    diff = a[:, None] - a[None, :]
    numerator = d[:, None] - d[None, :]
    fdiv = np.empty_like(diff)
    mask = np.abs(diff) > 1e-12
    fdiv[mask] = numerator[mask] / diff[mask]
    fdiv[~mask] = 0.5 * (d[:, None] + d[None, :])[~mask]
    laps_tilde = np.einsum("ia,eij,jb->eab", vecs, LE, vecs, optimize=True)
    dp_tilde = -duration * fdiv[None, :, :] * laps_tilde
    dq = np.einsum("ia,eab,b->ei", vecs, dp_tilde, vecs.T @ q, optimize=True)
    return pmat, dq


def static_value_gradient(q0: np.ndarray, y: np.ndarray, horizon: float) -> tuple[float, np.ndarray]:
    pmat, dqs = frechet_slice(y, horizon, q0)
    qT = pmat @ q0
    return chi2(qT), 2.0 * dqs @ qT


def sliced_value_gradient(flat_y: np.ndarray, q0: np.ndarray, horizon: float,
                          slices: int, maximize: bool = False) -> tuple[float, np.ndarray]:
    """Exact endpoint value and gradient for equal-duration piecewise controls."""
    controls = np.asarray(flat_y, dtype=float).reshape(slices, M)
    dt = horizon / slices
    qs = [np.asarray(q0, dtype=float).copy()]
    props: list[np.ndarray] = []
    local_dq: list[np.ndarray] = []
    for y in controls:
        pmat, dq = frechet_slice(y, dt, qs[-1])
        props.append(pmat)
        local_dq.append(dq)
        qs.append(pmat @ qs[-1])
    sign = -1.0 if maximize else 1.0
    value = sign * chi2(qs[-1])
    adj = sign * 2.0 * qs[-1]
    grad = np.empty((slices, M))
    for k in range(slices - 1, -1, -1):
        grad[k] = local_dq[k] @ adj
        adj = props[k].T @ adj
    return value, grad.ravel()


def gradient_check(seed: int = 17) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    y = 0.15 + 0.8 * rng.random(M)
    q = rng.normal(size=N)
    q -= SQRT_PI * np.dot(SQRT_PI, q)
    dt = 0.37
    value, analytic = static_value_gradient(q, y, dt)
    eps = 2e-7
    finite = np.empty(M)
    for e in range(M):
        yp, ym = y.copy(), y.copy()
        yp[e] += eps
        ym[e] -= eps
        finite[e] = (endpoint_static(q, yp, dt) - endpoint_static(q, ym, dt)) / (2.0 * eps)
    abs_err = float(np.max(np.abs(analytic - finite)))
    rel_err = float(np.max(np.abs(analytic - finite) / np.maximum(1e-12, np.abs(finite))))
    return {"objective": value, "max_absolute_error": abs_err, "max_relative_error": rel_err}


def static_kkt(q0: np.ndarray, y: np.ndarray, horizon: float, ymin: float,
               maximize: bool) -> dict[str, object]:
    value, grad = static_value_gradient(q0, y, horizon)
    # Convert to minimization gradient when maximizing.
    eff = -grad if maximize else grad
    tol = 5e-7
    margins = np.empty(M)
    for e, ye in enumerate(y):
        if ye <= ymin + tol:
            margins[e] = eff[e]          # must be >=0 at lower bound
        elif ye >= 1.0 - tol:
            margins[e] = -eff[e]         # must be >=0 at upper bound
        else:
            margins[e] = -abs(eff[e])    # zero in the interior
    return {
        "value": value,
        "gradient": grad.tolist(),
        "minimum_kkt_margin": float(np.min(margins)),
        "maximum_interior_abs_gradient": float(max([abs(eff[e]) for e in range(M)
                                                      if ymin + tol < y[e] < 1 - tol] or [0.0])),
    }


def optimize_static(q0: np.ndarray, horizon: float, ymin: float, maximize: bool,
                    seed: int = 2026, random_starts: int = 80,
                    run_direct: bool = True) -> dict[str, object]:
    """Re-run the numerical static search used for the baselines."""
    rng = np.random.default_rng(seed)
    sign = -1.0 if maximize else 1.0

    def fg(y: np.ndarray) -> tuple[float, np.ndarray]:
        value, grad = static_value_gradient(q0, y, horizon)
        return sign * value, sign * grad

    bounds = [(ymin, 1.0)] * M
    starts = [np.full(M, ymin), np.ones(M)]
    if run_direct:
        res_d = direct(lambda y: fg(y)[0], bounds, maxfun=12000, locally_biased=True, f_min_rtol=1e-9)
        starts.append(np.asarray(res_d.x))
    starts.extend(ymin + (1.0 - ymin) * rng.random((random_starts, M)))
    best = None
    for start in starts:
        res = minimize(fg, start, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 1500, "ftol": 1e-15, "gtol": 1e-10, "maxls": 60})
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None
    return {
        "control": np.clip(best.x, ymin, 1.0).tolist(),
        "endpoint": float(sign * best.fun),
        "success": bool(best.success),
        "message": str(best.message),
        "evaluations": int(best.nfev),
    }
