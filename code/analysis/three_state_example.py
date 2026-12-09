"""Minimal three-state example of the Supplemental Material.

Chain 1-2-3 with beta*E = (0, 1, 0.5), maximal conductances sqrt(pi_i pi_j),
y_min = 0.05, p0 = (0.2, 0.6, 0.2), and T = 1/gamma_1. Edge {2,3} is kept closed
until a time tau and then opened; edge {1,2} is open throughout. Prints the numbers
quoted in the SM and in the Letter (the 51-fold reduction).
"""

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar

BETA_E = np.array([0.0, 1.0, 0.5])
EDGES = [(0, 1), (1, 2)]
Y_MIN = 0.05
P0 = np.array([0.2, 0.6, 0.2])
INTERVALS = 60
STARTS = 12

PI = np.exp(-BETA_E) / np.exp(-BETA_E).sum()
G_BAR = np.array([np.sqrt(PI[i] * PI[j]) for i, j in EDGES])
Q0 = (P0 - PI) / np.sqrt(PI)


def edge_generators():
    """L_e = g_e |v_e><v_e| with v_e = Pi^(-1/2) (|i> - |j>)."""
    generators = []
    for (i, j), g in zip(EDGES, G_BAR):
        v = np.zeros(3)
        v[i], v[j] = 1 / np.sqrt(PI[i]), -1 / np.sqrt(PI[j])
        generators.append(g * np.outer(v, v))
    return np.array(generators)


L_EDGES = edge_generators()
RATES, MODES = np.linalg.eigh(L_EDGES.sum(axis=0))
GAMMA_1 = RATES[1]
T = 1 / GAMMA_1


def step(q, y, duration):
    """Propagate q for a time `duration` under constant controls y."""
    rates, vectors = np.linalg.eigh(np.tensordot(y, L_EDGES, axes=1))
    return vectors @ (np.exp(-rates * duration) * (vectors.T @ q))


def chi2(q):
    return float(q @ q)


def kl(q):
    p = PI + np.sqrt(PI) * q
    return float(p @ np.log(p / PI))


def single_switch(tau):
    """Terminal q when edge {2,3} is closed on [0, tau] and open afterwards."""
    q = step(Q0, np.array([1.0, Y_MIN]), tau)
    return step(q, np.ones(2), T - tau)


def piecewise(controls):
    """Terminal q for controls of shape (INTERVALS, 2) on equal time intervals."""
    q = Q0
    for y in controls:
        q = step(q, y, T / INTERVALS)
    return q


def best_static(distance):
    """Best time-independent controls in the box, from a grid of starts."""
    best = None
    for start in np.array(np.meshgrid([Y_MIN, 0.5, 1.0], [Y_MIN, 0.5, 1.0])).reshape(2, -1).T:
        result = minimize(lambda y: np.log(distance(step(Q0, y, T))), start,
                          bounds=[(Y_MIN, 1.0)] * 2, method="L-BFGS-B")
        if best is None or result.fun < best.fun:
            best = result
    return best.x, float(np.exp(best.fun))


def free_search():
    """Minimize ln chi2(T) over all 2*INTERVALS control values, each free in [Y_MIN, 1]."""
    rng = np.random.default_rng(0)
    starts = [np.ones((INTERVALS, 2)), np.full((INTERVALS, 2), Y_MIN)]
    starts += [rng.uniform(Y_MIN, 1.0, (INTERVALS, 2)) for _ in range(STARTS - 2)]
    best = None
    for start in starts:
        result = minimize(
            lambda y: np.log(chi2(piecewise(y.reshape(INTERVALS, 2)))), start.ravel(),
            bounds=[(Y_MIN, 1.0)] * (2 * INTERVALS), method="L-BFGS-B",
            options={"maxiter": 2000, "maxfun": 10**6, "ftol": 1e-14, "gtol": 1e-10},
        )
        if best is None or result.fun < best.fun:
            best = result
    return best.x.reshape(INTERVALS, 2), float(np.exp(best.fun))


def main():
    np.set_printoptions(precision=4, suppress=True)
    print("pi =", PI, " g_12 = %.4f  g_23 = %.4f" % tuple(G_BAR))
    print("gamma_1 = %.4f  gamma_2/gamma_1 = %.3f  T = 1/gamma_1" % (GAMMA_1, RATES[2] / GAMMA_1))
    commutator = L_EDGES[0] @ L_EDGES[1] - L_EDGES[1] @ L_EDGES[0]
    print("norm of [L_12, L_23] = %.4f" % np.linalg.norm(commutator))

    q_open = step(Q0, np.ones(2), T)
    slow_amplitude = lambda tau: MODES[:, 1] @ single_switch(tau)
    tau_star = brentq(slow_amplitude, 0.0, 0.5 * T)
    print("slow-mode amplitude vanishes at tau* = %.4f/gamma_1" % (tau_star * GAMMA_1))

    for name, distance in (("chi2", chi2), ("KL", kl)):
        best = minimize_scalar(lambda tau: np.log(distance(single_switch(tau))),
                               bounds=(0.0, T), method="bounded", options={"xatol": 1e-12})
        timed = distance(single_switch(best.x))
        y_static, static = best_static(distance)
        print("%-4s best tau = %.4f/gamma_1 | gain over all-open = %.1f | "
              "best static y = (%.3f, %.3f), gain over it = %.2f"
              % (name, best.x * GAMMA_1, distance(q_open) / timed, *y_static, static / timed))
        if name == "chi2":
            tau_chi2, timed_chi2 = best.x, timed

    controls, found = free_search()
    closed = controls[:, 1] < (1 + Y_MIN) / 2
    interior = np.sum((controls > Y_MIN + 1e-6) & (controls < 1 - 1e-6))
    print("free search, %d intervals, %d starts: chi2(T) = %.6e (single switch: %.6e)"
          % (INTERVALS, STARTS, found, timed_chi2))
    # An interior value on one interval stands for a switch inside that interval.
    closed_time = (T / INTERVALS) * ((1 - controls[:, 1]) / (1 - Y_MIN)).sum()
    print("  edge {1,2} minimum control = %.4f; edge {2,3} closed on intervals %d-%d; "
          "%d interior value(s); equivalent switching time %.4f/gamma_1 (single switch: %.4f/gamma_1)"
          % (controls[:, 0].min(), np.flatnonzero(closed)[0] + 1, np.flatnonzero(closed)[-1] + 1,
             interior, closed_time * GAMMA_1, tau_chi2 * GAMMA_1))


if __name__ == "__main__":
    main()
