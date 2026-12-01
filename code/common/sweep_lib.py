"""
Batched optimization of barrier-gate schedules for many instances at once (numpy only).

Conventions (as in the manuscript / repository): pi_i = exp(-E_i)/Z (beta=1); edge e={i,j} has
conductance g_e = gbar_e * y_e, y_e in [ymin, 1], gbar_e = sqrt(pi_i pi_j) * exp(zeta_e);
|q> = Pi^{-1/2}(|p>-|pi>); dq/dt = -L[y] q, L[y] = sum_e y_e L_e, L_e = gbar_e |v_e><v_e|,
|v_e> = Pi^{-1/2}(|i>-|j>).  chi^2 = <q|q>.

Optimizer: piecewise-constant controls on K equal bins, projected gradient descent with the EXACT
Frechet derivative of each bin propagator (divided-difference formula), objective evaluated exactly.
Terminal cost: 'chi2' (minimize <q(T)|q(T)>) or 'kl' (minimize D_KL[p(T)||pi]).
All reported gains are those of the best protocol found; they are lower bounds on the true optimum.
"""

import numpy as np


def build_instances(N, edges, Es, zetas):
    """Es: (B,N) energies; zetas: (B,E) log-conductance offsets. Returns Lall (B,E,N,N), pis (B,N), gbar (B,E)."""
    B = len(Es)
    E = len(edges)
    pis = np.exp(-np.asarray(Es, float))
    pis /= pis.sum(1, keepdims=True)
    Lall = np.zeros((B, E, N, N))
    gbar = np.zeros((B, E))
    for k, (i, j) in enumerate(edges):
        g = np.sqrt(pis[:, i] * pis[:, j]) * np.exp(zetas[:, k])
        v = np.zeros((B, N))
        v[:, i] = pis[:, i] ** -0.5
        v[:, j] = -pis[:, j] ** -0.5
        Lall[:, k] = g[:, None, None] * v[:, :, None] * v[:, None, :]
        gbar[:, k] = g
    return Lall, pis, gbar


def q_from_p(p, pi):
    return (p - pi) / np.sqrt(pi)


def kl_from_q(q, pi):
    p = np.clip(pi + np.sqrt(pi) * q, 1e-300, None)
    return np.sum(p * np.log(p / pi), axis=-1)


def _eig_prop(Lk, dt):
    w, V = np.linalg.eigh(Lk)
    a = -dt * w
    d = np.exp(a)
    M = np.einsum("bij,bj,bkj->bik", V, d, V)
    diff = a[:, :, None] - a[:, None, :]
    num = d[:, :, None] - d[:, None, :]
    fdiv = np.where(
        np.abs(diff) > 1e-10,
        num / np.where(np.abs(diff) > 1e-10, diff, 1.0),
        0.5 * (d[:, :, None] + d[:, None, :]),
    )
    return M, V, fdiv


def propagate(Lall, y, q0, T):
    """y (B,K,E) -> q(T) (B,N)"""
    B, K, E = y.shape
    dt = T / K
    q = q0.copy()
    for k in range(K):
        Lk = np.einsum("be,benm->bnm", y[:, k], Lall)
        M, _, _ = _eig_prop(Lk, dt)
        q = np.einsum("bnm,bm->bn", M, q)
    return q


def terminal_cost(q, pi, kind):
    if kind == "chi2":
        return np.einsum("bn,bn->b", q, q)
    return kl_from_q(q, pi)


def terminal_grad(q, pi, kind):
    if kind == "chi2":
        return 2 * q
    p = np.clip(pi + np.sqrt(pi) * q, 1e-300, None)
    return np.sqrt(pi) * (np.log(p / pi) + 1.0)


def optimize(
    Lall,
    pi,
    q0,
    T,
    K=40,
    ymin=0.05,
    iters=400,
    alpha=0.05,
    kind="chi2",
    y_init=None,
    seed=0,
    decay=0.997,
):
    """Projected gradient descent on piecewise-constant controls; returns best cost (B,) and best y (B,K,E)."""
    B, E = Lall.shape[:2]
    dt = T / K
    y = np.ones((B, K, E)) if y_init is None else np.clip(y_init.copy(), ymin, 1.0)
    best = terminal_cost(propagate(Lall, y, q0, T), pi, kind)
    ybest = y.copy()
    # Use batched matrices: B instances, K time bins, and E edges.
    for it in range(iters):
        # 1. Propagate forward, storing the state and propagator for each time bin.
        qs = [q0.copy()]
        Ms = []
        Vs = []
        Fs = []
        for k in range(K):
            Lk = np.einsum("be,benm->bnm", y[:, k], Lall)
            M, V, fdiv = _eig_prop(Lk, dt)
            Ms.append(M)
            Vs.append(V)
            Fs.append(fdiv)
            qs.append(np.einsum("bnm,bm->bn", M, qs[-1]))
        # 2. Propagate the adjoint backward to compute exact gradients for each edge.
        eta = terminal_grad(qs[K], pi, kind)
        grad = np.zeros((B, K, E))
        for k in range(K - 1, -1, -1):
            V = Vs[k]
            et = np.einsum("bnm,bn->bm", V, eta)  # V^T eta_{k+1}
            qt = np.einsum("bnm,bn->bm", V, qs[k])  # V^T q_k
            Vt = np.transpose(V, (0, 2, 1))[:, None]
            Lt = Vt @ Lall @ V[:, None]  # (B,E,N,N): V^T L_e V
            W = et[:, :, None] * Fs[k] * qt[:, None, :]  # (B,N,N)
            grad[:, k, :] = -dt * np.einsum("beac,bac->be", Lt, W)
            eta = np.einsum(
                "bnm,bm->bn", Ms[k], eta
            )  # eta_k = M_k^T eta_{k+1} (M symmetric)
        # 3. Apply an Adam update to log(cost), then clip controls to [ymin, 1].
        if it == 0:
            m = np.zeros_like(grad)
            v = np.zeros_like(grad)
        g = grad / (terminal_cost(qs[K], pi, kind)[:, None, None] + 1e-300)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        mh = m / (1 - 0.9 ** (it + 1))
        vh = v / (1 - 0.999 ** (it + 1))
        step = alpha * (decay**it)
        y = np.clip(y - step * mh / (np.sqrt(vh) + 1e-12), ymin, 1.0)
        # 4. Retain the best protocol found so far for each instance.
        val = terminal_cost(propagate(Lall, y, q0, T), pi, kind)
        better = val < best
        best = np.where(better, val, best)
        ybest[better] = y[better]
    return best, ybest


def multistart(
    Lall, pi, q0, T, K=40, ymin=0.05, iters=400, kind="chi2", starts=3, seed=0
):
    rng = np.random.default_rng(seed)
    best, yb = optimize(Lall, pi, q0, T, K, ymin, iters, kind=kind)
    B, E = Lall.shape[:2]
    for s in range(starts - 1):
        y0 = rng.uniform(ymin, 1.0, size=(B, K, E))
        b2, y2 = optimize(
            Lall, pi, q0, T, K, ymin, iters, kind=kind, y_init=y0, seed=s + 1
        )
        better = b2 < best
        best = np.where(better, b2, best)
        yb[better] = y2[better]
    return best, yb


def all_open_spectrum(Lall):
    w, V = np.linalg.eigh(Lall.sum(1))
    order = np.argsort(w, axis=1)
    w = np.take_along_axis(w, order, 1)
    V = np.take_along_axis(V, order[:, None, :], 2)
    return w, V


def open_cost(Lall, q0, T, pi, kind):
    w, V = all_open_spectrum(Lall)
    c = np.einsum("bnm,bn->bm", V, q0)
    qT = np.einsum("bnm,bm->bn", V, c * np.exp(-w * T))
    return terminal_cost(qT, pi, kind)


def open_arrival(Lall, q0, eps, tmax_factor=200.0):
    """time for all-open dynamics to reach chi2 = eps (bisection on a monotone function)."""
    w, V = all_open_spectrum(Lall)
    c2 = np.einsum("bnm,bn->bm", V, q0) ** 2
    g1 = w[:, 1]
    out = np.zeros(len(q0))
    for b in range(len(q0)):
        f = lambda s: np.sum(c2[b] * np.exp(-2 * w[b] * s)) - eps[b]
        lo, hi = 0.0, tmax_factor / g1[b]
        if f(lo) <= 0:
            out[b] = 0.0
            continue
        if f(hi) > 0:
            out[b] = np.inf
            continue
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if f(mid) > 0:
                lo = mid
            else:
                hi = mid
        out[b] = 0.5 * (lo + hi)
    return out


def protocol_stats(y, ymin, tol=0.05):
    """fraction of (bin,edge) entries at a bound; number of switches (changes > 0.5 between consecutive bins)."""
    at_bound = ((y <= ymin + tol) | (y >= 1 - tol)).reshape(len(y), -1).mean(1)
    switches = (np.abs(np.diff(y, axis=1)) > 0.5).reshape(len(y), -1).sum(1)
    return at_bound, switches
