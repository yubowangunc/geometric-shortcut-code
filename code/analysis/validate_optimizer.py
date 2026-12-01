"""Check the batched sweep optimizer on the six-state example (chi-square reference gain 130.3)."""

import time

import numpy as np
from model import fl_model as fm
from common.sweep_lib import build_instances, multistart, open_cost, protocol_stats


def main():
    """Run the calculations in order when this script is executed directly."""
    N = fm.N
    edges = [tuple(e) for e in fm.EDGES]
    Lall, pis, gbar = build_instances(
        N, edges, np.array([fm.E]), np.zeros((1, len(edges)))
    )
    q0 = np.array([fm.Q_ACCEL])
    pi = pis
    T = fm.T_ACCEL
    ymin = fm.YMIN_ACCEL
    open_val = open_cost(Lall, q0, T, pi, "chi2")
    for K, iters, starts, alpha in [(30, 400, 2, 0.05), (40, 800, 4, 0.05)]:
        t0 = time.time()
        best, yb = multistart(
            Lall, pi, q0, T, K=K, ymin=ymin, iters=iters, starts=starts
        )
        ab, sw = protocol_stats(yb, ymin)
        print(
            "K=%d iters=%d starts=%d: chi2_timed=%.4e gain=%.1f (reference 130.3) at-bound %.2f switches %d [%.0fs]"
            % (
                K,
                iters,
                starts,
                best[0],
                open_val[0] / best[0],
                ab[0],
                sw[0],
                time.time() - t0,
            )
        )


if __name__ == "__main__":
    main()
