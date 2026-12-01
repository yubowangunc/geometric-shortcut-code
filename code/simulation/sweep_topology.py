"""
Exhaustive topology sweep: every connected simple graph with N = 3..6 vertices (2+6+21+112 = 141 graphs,
networkx graph atlas).  For each graph: B instances with E_i ~ N(0, sigmaE^2), zeta_e ~ N(0, 0.5^2)
(gbar_e = sqrt(pi_i pi_j) e^{zeta_e}), p0 ~ Dirichlet(1), ymin = 0.05, horizon T = 2/gamma1 (per instance).
Optimize terminal chi^2 (K=30 bins, Adam on log-objective, 2 starts, 400 iterations).
Records per instance: gain = chi2_open/chi2_timed, dt*gamma1 (arrival-time saving under all-open
continuation), slow-mode overlap, terminal slow-mode weights, protocol stats.
Output: data/fig2_topology_sweep.json, used by Fig. 2 and SI Table S7.
Usage: python -m simulation.sweep_topology [sigmaE=1.0] [B=40] [outfile] [max_graphs]   (~35 min for the full sweep on 1 core)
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
    protocol_stats,
    q_from_p,
)


def main():
    """Run the calculations in order when this script is executed directly."""
    parser = argparse.ArgumentParser(
        description="Enumerate connected networks with 3-6 states and optimize their controls."
    )
    parser.add_argument("energy_spread", nargs="?", type=float, default=1.0)
    parser.add_argument("instances", nargs="?", type=int, default=40)
    parser.add_argument("output", nargs="?")
    parser.add_argument("max_graphs", nargs="?", type=int)
    args = parser.parse_args()
    if args.instances < 1 or (args.max_graphs is not None and args.max_graphs < 1):
        parser.error("instances and max_graphs must be positive integers")
    sigmaE = args.energy_spread
    B = args.instances
    outfile = args.output or DATA / "fig2_topology_sweep.json"
    MAXG = args.max_graphs
    ymin = 0.05
    K = 30
    ITERS = 400
    STARTS = 2
    TFAC = 2.0
    rng = np.random.default_rng(2026)

    graphs = [
        g
        for g in nx.graph_atlas_g()
        if 3 <= g.number_of_nodes() <= 6 and nx.is_connected(g)
    ]
    if MAXG:
        graphs = graphs[:: max(1, len(graphs) // MAXG)][:MAXG]
    print("connected graphs N=3..6:", len(graphs), flush=True)
    results = []
    t_start = time.time()
    for gi, G in enumerate(graphs):
        N = G.number_of_nodes()
        edges = [tuple(e) for e in G.edges()]
        E = len(edges)
        deg = np.array([d for _, d in G.degree()])
        Es = rng.normal(0, sigmaE, size=(B, N))
        zetas = rng.normal(0, 0.5, size=(B, E))
        Lall, pis, gbar = build_instances(N, edges, Es, zetas)
        p0 = rng.dirichlet(np.ones(N), size=B)
        q0 = q_from_p(p0, pis)
        w, V = all_open_spectrum(Lall)
        g1 = w[:, 1]
        Lall_s = Lall / g1[:, None, None, None]  # rescale so gamma1 = 1
        T = TFAC
        t0 = time.time()
        best, yb = multistart(
            Lall_s,
            pis,
            q0,
            T,
            K=K,
            ymin=ymin,
            iters=ITERS,
            kind="chi2",
            starts=STARTS,
            seed=gi,
        )
        chi_open = open_cost(Lall_s, q0, T, pis, "chi2")
        gain = chi_open / best
        t_open = open_arrival(Lall_s, q0, best)  # gamma1 = 1 units
        dt = t_open - T
        ws, Vs = all_open_spectrum(Lall_s)
        c = np.einsum("bnm,bn->bm", Vs, q0)
        c1 = c[:, 1]
        n0 = np.einsum("bn,bn->b", q0, q0)
        qT = propagate(Lall_s, yb, q0, T)
        c1T = np.einsum("bn,bn->b", Vs[:, :, 1], qT)
        c1_open_T = c1 * np.exp(-T)
        ab, sw = protocol_stats(yb, ymin)
        for b in range(B):
            results.append(
                dict(
                    graph=gi,
                    N=N,
                    E=E,
                    cyclomatic=E - N + 1,
                    noncomm_pairs=int(np.sum(deg * (deg - 1) // 2)),
                    maxdeg=int(deg.max()),
                    is_tree=bool(E == N - 1),
                    gap_ratio=float(ws[b, 2] / ws[b, 1]),
                    gain=float(gain[b]),
                    dt_g1=float(dt[b]),
                    chi_open=float(chi_open[b]),
                    chi_timed=float(best[b]),
                    overlap=float(c1[b] ** 2 / n0[b]),
                    c1_reduction=(
                        float(abs(c1T[b]) / abs(c1_open_T[b]))
                        if c1_open_T[b] != 0
                        else np.nan
                    ),
                    c1_sign_flip=bool(np.sign(c1T[b]) != np.sign(c1[b])),
                    slow_open_sq=float(c1_open_T[b] ** 2),
                    slow_timed_sq=float(c1T[b] ** 2),
                    at_bound=float(ab[b]),
                    switches=int(sw[b]),
                )
            )
        print(
            "graph %3d/%d N=%d E=%2d pairs=%2d: gain med %.2f 90%% %.1f | dt med %.2f 90%% %.2f | %.0fs (total %.0f min)"
            % (
                gi + 1,
                len(graphs),
                N,
                E,
                int(np.sum(deg * (deg - 1) // 2)),
                np.median(gain),
                np.percentile(gain, 90),
                np.median(dt),
                np.percentile(dt, 90),
                time.time() - t0,
                (time.time() - t_start) / 60,
            ),
            flush=True,
        )
        write_json(
            outfile,
            dict(
                sigmaE=sigmaE,
                B=B,
                ymin=ymin,
                K=K,
                iters=ITERS,
                starts=STARTS,
                T_over_tau1=TFAC,
                seed=2026,
                results=results,
            ),
            indent=None,
        )
    print("done", flush=True)


if __name__ == "__main__":
    main()
