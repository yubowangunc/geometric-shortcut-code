"""Random graphs at larger N (ER at two densities; two-module stochastic block model with a bottleneck).
30 instances each; same conventions as the sweep (E~N(0,1), zeta~N(0,0.5^2), Dirichlet p0, ymin=0.05, T=2/gamma1).
Output: data/fig2_random_graphs.json, used by Fig. 2(a) and SI Table S7.
"""

import argparse
import time

import networkx as nx
import numpy as np
from common.paths import DATA
from common.io_utils import write_json
from common.sweep_lib import (
    all_open_spectrum,
    build_instances,
    multistart,
    open_arrival,
    open_cost,
    propagate,
    q_from_p,
)


def main():
    """Run the calculations in order when this script is executed directly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use fewer samples and iterations; write results to *_quick.json",
    )
    args = parser.parse_args()
    QUICK = args.quick
    rng = np.random.default_rng(21)

    def er(N, p):
        while True:
            G = nx.gnp_random_graph(N, p, seed=int(rng.integers(1e9)))
            if nx.is_connected(G):
                return G

    def sbm(N, pin, pout):
        while True:
            G = nx.stochastic_block_model(
                [N // 2, N - N // 2],
                [[pin, pout], [pout, pin]],
                seed=int(rng.integers(1e9)),
            )
            if nx.is_connected(G):
                return G

    out = []
    SPECS = [
        (
            8,
            [
                ("ER <k>=3", lambda: er(8, 3 / 7)),
                ("ER <k>=5", lambda: er(8, 5 / 7)),
                ("SBM bottleneck", lambda: sbm(8, 0.8, 0.08)),
            ],
        ),
        (
            12,
            [
                ("ER <k>=3", lambda: er(12, 3 / 11)),
                ("ER <k>=6", lambda: er(12, 6 / 11)),
                ("SBM bottleneck", lambda: sbm(12, 0.7, 0.04)),
            ],
        ),
        (
            20,
            [
                ("ER <k>=3", lambda: er(20, 3 / 19)),
                ("ER <k>=8", lambda: er(20, 8 / 19)),
                ("SBM bottleneck", lambda: sbm(20, 0.5, 0.02)),
            ],
        ),
    ]
    if QUICK:
        SPECS = SPECS[:1]
    for N, specs in SPECS:
        for name, gen in specs:
            B = 10 if QUICK else 30
            t0 = time.time()
            Ls, pis_l, q0s = [], [], []
            for b in range(B):
                G = gen()
                edges = [tuple(e) for e in G.edges()]
                E = rng.normal(0, 1, N)
                z = rng.normal(0, 0.5, len(edges))
                L, pi, _ = build_instances(N, edges, E[None], z[None])
                Ls.append((L[0], len(edges)))
                pis_l.append(pi[0])
                p0 = rng.dirichlet(np.ones(N))
                q0s.append(q_from_p(p0, pi[0]))
            Emax = max(ne for _, ne in Ls)
            Lall = np.zeros((B, Emax, N, N))
            for b, (L, ne) in enumerate(Ls):
                Lall[b, :ne] = L
            pis = np.array(pis_l)
            q0 = np.array(q0s)
            w, V = all_open_spectrum(Lall)
            g1 = w[:, 1]
            Lall = Lall / g1[:, None, None, None]
            T = 2.0
            best, yb = multistart(
                Lall,
                pis,
                q0,
                T,
                K=30,
                ymin=0.05,
                iters=100 if QUICK else 400,
                starts=2,
                seed=N,
            )
            gain = open_cost(Lall, q0, T, pis, "chi2") / best
            dt = open_arrival(Lall, q0, best) - T
            ws, Vs = all_open_spectrum(Lall)
            c1 = np.einsum("bn,bn->b", Vs[:, :, 1], q0)
            qT = propagate(Lall, yb, q0, T)
            c1T = np.einsum("bn,bn->b", Vs[:, :, 1], qT)
            rec = dict(
                N=N,
                ensemble=name,
                mean_edges=float(np.mean([ne for _, ne in Ls])),
                gain_median=float(np.median(gain)),
                gain_p90=float(np.percentile(gain, 90)),
                frac_gt_1p1=float(np.mean(gain > 1.1)),
                dt_median=float(np.median(dt)),
                dt_p90=float(np.percentile(dt, 90)),
                c1_flip=float(np.mean(np.sign(c1T) != np.sign(c1))),
                gap_ratio_median=float(np.median(ws[:, 2] / ws[:, 1])),
                gain=gain.tolist(),
                dt=dt.tolist(),
                gap_ratio=(ws[:, 2] / ws[:, 1]).tolist(),
                overlap=(c1**2 / np.einsum("bn,bn->b", q0, q0)).tolist(),
            )
            out.append(rec)
            write_json(
                f"{DATA}/fig2_random_graphs%s.json" % ("_quick" if QUICK else ""),
                out,
                indent=1,
            )
            print(
                "N=%2d %-15s <E>=%5.1f: gain med %.2f p90 %.3g (>1.1: %.0f%%) | dt med %.2f p90 %.2f | c1 flip %.0f%% | g2/g1 %.2f | %.0fs"
                % (
                    N,
                    name,
                    rec["mean_edges"],
                    rec["gain_median"],
                    rec["gain_p90"],
                    100 * rec["frac_gt_1p1"],
                    rec["dt_median"],
                    rec["dt_p90"],
                    100 * rec["c1_flip"],
                    rec["gap_ratio_median"],
                    time.time() - t0,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
