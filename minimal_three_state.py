#!/usr/bin/env python3
"""Minimal three-state realization of festina lente relaxation.

Self-contained (does not import the six-state model).  A complete-graph
three-state reversible network already exhibits a finite-time gap between the
pointwise-steepest control (all-open) and a time-ordered protocol: holding one
barrier high for an initial interval and then opening everything reaches
equilibrium strictly sooner than all-open at the target time.  This is the
smallest possible realization: a two-state chain has a one-dimensional physical
subspace on which all generators commute, so by the commuting no-go theorem it
cannot show the effect.

Outputs ``data/minimal_three_state.json``.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parent
DATADIR = ROOT / "data"

# --- triangle (complete graph K3) ---
E = np.array([0.3, 1.7, 0.9])
EDGES = [(0, 1), (1, 2), (0, 2)]
P0 = np.array([0.70, 0.05, 0.25])
T = 1.0
YMIN = 0.05

Z = np.exp(-E).sum()
PI = np.exp(-E) / Z
SQRT_PI = np.sqrt(PI)
N = 3
M = len(EDGES)
GBAR = np.array([np.exp(-0.5 * (E[i] + E[j])) / Z for i, j in EDGES])
LE = np.empty((M, N, N))
for e, (i, j) in enumerate(EDGES):
    v = np.zeros(N)
    v[i] = 1.0 / SQRT_PI[i]
    v[j] = -1.0 / SQRT_PI[j]
    LE[e] = GBAR[e] * np.outer(v, v)


def laplacian(y):
    return np.tensordot(np.asarray(y, float), LE, axes=(0, 0))


def q_from_p(p):
    return (np.asarray(p, float) - PI) / SQRT_PI


def chi2(q):
    return float(np.dot(q, q))


def prop(y, dt):
    return expm(-laplacian(y) * float(dt))


Q0 = q_from_p(P0)


def endpoint_all_open():
    return chi2(prop(np.ones(M), T) @ Q0)


def endpoint_closed_then_open(closed_edges, frac):
    """Stage 1: hold ``closed_edges`` at YMIN (others open) for frac*T.
    Stage 2: all-open for the remainder."""
    y1 = np.ones(M)
    for e in closed_edges:
        y1[e] = YMIN
    q = prop(y1, frac * T) @ Q0
    q = prop(np.ones(M), (1.0 - frac) * T) @ q
    return chi2(q)


def optimize_closed_then_open():
    """Search single- and pair-closed first stages and the switch fraction."""
    best = None
    candidates = [list(c) for r in (1, 2) for c in combinations(range(M), r)]
    fracs = np.linspace(0.02, 0.98, 49)
    for closed in candidates:
        for f in fracs:
            val = endpoint_closed_then_open(closed, f)
            if best is None or val < best[0]:
                best = (val, closed, float(f))
    # local refinement of the switch fraction for the best edge set
    val, closed, f = best
    grid = np.linspace(max(0.01, f - 0.04), min(0.99, f + 0.04), 81)
    for ff in grid:
        v = endpoint_closed_then_open(closed, ff)
        if v < val:
            val, f = v, float(ff)
    return val, closed, f


def commutator_norms():
    out = {}
    for a, b in combinations(range(M), 2):
        c = LE[a] @ LE[b] - LE[b] @ LE[a]
        out[f"[L{a+1},L{b+1}]"] = float(np.linalg.norm(c, 2))
    return out


def main():
    open_chi2 = endpoint_all_open()
    timed_chi2, closed, frac = optimize_closed_then_open()
    gain = open_chi2 / timed_chi2
    out = {
        "description": "Minimal three-state (K3) festina lente realization.",
        "energies": E.tolist(),
        "edges_1based": [[i + 1, j + 1] for i, j in EDGES],
        "gbar": GBAR.tolist(),
        "equilibrium_pi": PI.tolist(),
        "initial_state": P0.tolist(),
        "T": T, "ymin": YMIN,
        "all_open_chi2_T": open_chi2,
        "closed_then_open": {
            "closed_edges_1based": [c + 1 for c in closed],
            "switch_fraction": frac,
            "switch_time": frac * T,
            "chi2_T": timed_chi2,
        },
        "gain_over_all_open": gain,
        "edge_commutator_2norms": commutator_norms(),
        "note": "Two states are impossible: a 1D physical subspace forces all "
                "generators to commute (commuting no-go theorem).",
    }
    DATADIR.mkdir(exist_ok=True)
    (DATADIR / "minimal_three_state.json").write_text(json.dumps(out, indent=2))

    print("Minimal three-state (K3) festina lente realization")
    print(f"  energies            E = {E.tolist()}")
    print(f"  equilibrium        pi = {np.round(PI, 6).tolist()}")
    print(f"  initial state      p0 = {P0.tolist()}   (T={T}, ymin={YMIN})")
    print(f"  edges (1-based)       = {[[i+1, j+1] for i, j in EDGES]}")
    print(f"  all-open      chi2(T) = {open_chi2:.6e}")
    print(f"  closed->open  chi2(T) = {timed_chi2:.6e}  "
          f"(close edge {[c+1 for c in closed]} for first "
          f"{frac*100:.0f}% of T, then all-open)")
    print(f"  finite-time gain      = {gain:.3f}x over all-open")
    print(f"  edge commutator 2-norms: "
          f"{ {k: round(v,3) for k,v in commutator_norms().items()} }")


if __name__ == "__main__":
    main()
