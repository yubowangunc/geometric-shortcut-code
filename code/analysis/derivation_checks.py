"""Numerical checks of two statements in the Supplemental Material.

(1) Edge generators commute unless the edges share a vertex.
(2) Closing {e5, e7, e8} removes the slow mode of the six-state example at the quoted time.
"""

import numpy as np
from scipy.optimize import brentq
from model import fl_model as fm
from common.sweep_lib import build_instances


def main():
    """Run the calculations in order when this script is executed directly."""
    rng = np.random.default_rng(3)
    np.set_printoptions(precision=4, suppress=True)

    def inst(N, edges, E, zeta=None):
        zeta = np.zeros((1, len(edges))) if zeta is None else zeta[None]
        Lall, pis, gbar = build_instances(N, edges, np.array([E]), zeta)
        return Lall[0], pis[0], gbar[0]

    print(
        "=== [L_e,L_e'] != 0 iff shared vertex (random 6-state complete graph) ==="
    )
    N = 6
    edges = [(i, j) for i in range(N) for j in range(i + 1, N)]
    L, pi, gb = inst(N, edges, rng.normal(0, 1, N), rng.normal(0, 0.5, len(edges)))
    ok = True
    for a in range(len(edges)):
        for b in range(a + 1, len(edges)):
            shared = len(set(edges[a]) & set(edges[b])) > 0
            nz = np.linalg.norm(L[a] @ L[b] - L[b] @ L[a]) > 1e-10
            ok &= shared == nz
    print("  all 105 pairs consistent:", ok)

    print("=== SI arrival-time section: closing {e5,e7,e8} removes the slow mode ===")
    u1 = np.linalg.eigh(fm.laplacian(np.ones(fm.M)))[1][:, 1]
    y = np.ones(fm.M)
    y[[4, 6, 7]] = 0.05
    wc, Vc = np.linalg.eigh(fm.laplacian(y))
    cc = Vc.T @ fm.Q_ACCEL
    slow = lambda t: u1 @ (Vc @ (cc * np.exp(-wc * t)))
    tau = brentq(slow, 1.0, 2.5)
    print("  tau=%.10f, slow residual=%.3e" % (tau, slow(tau)))
    assert abs(tau - 1.6965581751102743) < 1e-8


if __name__ == "__main__":
    main()
