"""Recover terminal slow-mode contributions for the Figure 2 network ensemble."""

import networkx as nx
import numpy as np

from common.sweep_lib import all_open_spectrum, build_instances, q_from_p


def recover_slow_mode_weights(sweep):
    """Return squared terminal projections onto each all-open slowest mode.

    Recent sweeps save both projections directly. The original sweep saved
    their amplitude ratio; recreate its seeded all-open baselines and verify
    them against the saved costs, initial overlaps, and spectral gaps.
    """
    rows = sweep["results"]
    if all("slow_open_sq" in row and "slow_timed_sq" in row for row in rows):
        return (
            np.array([row["slow_open_sq"] for row in rows]),
            np.array([row["slow_timed_sq"] for row in rows]),
            {"method": "saved terminal projections"},
        )

    graphs = [
        graph for graph in nx.graph_atlas_g()
        if 3 <= graph.number_of_nodes() <= 6 and nx.is_connected(graph)
    ]
    batch_size = sweep["B"]
    if len(rows) != len(graphs) * batch_size:
        raise ValueError("Legacy recovery requires the complete graph-atlas sweep.")
    seed = sweep.get("seed", 2026)
    rng = np.random.default_rng(seed)
    horizon = sweep["T_over_tau1"]
    slow_open = []
    errors = []
    for graph_index, graph in enumerate(graphs):
        n = graph.number_of_nodes()
        edges = list(graph.edges())
        energies = rng.normal(0, sweep["sigmaE"], size=(batch_size, n))
        offsets = rng.normal(0, 0.5, size=(batch_size, len(edges)))
        generators, pi, _ = build_instances(n, edges, energies, offsets)
        p0 = rng.dirichlet(np.ones(n), size=batch_size)
        q0 = q_from_p(p0, pi)
        rates, _ = all_open_spectrum(generators)
        generators = generators / rates[:, 1, None, None, None]
        rates, basis = all_open_spectrum(generators)
        initial_modes = np.einsum("bnm,bn->bm", basis, q0)
        final_modes = initial_modes * np.exp(-rates * horizon)
        q_open = np.einsum("bnm,bm->bn", basis, final_modes)
        chi_open = np.einsum("bn,bn->b", q_open, q_open)
        group = rows[graph_index * batch_size:(graph_index + 1) * batch_size]
        if any(
            row["graph"] != graph_index or row["N"] != n or row["E"] != len(edges)
            for row in group
        ):
            raise ValueError("Saved graph order does not match the seeded ensemble.")
        saved_chi = np.array([row["chi_open"] for row in group])
        np.testing.assert_allclose(chi_open, saved_chi, rtol=1e-9, atol=0)
        norm0 = np.einsum("bn,bn->b", q0, q0)
        np.testing.assert_allclose(
            initial_modes[:, 1] ** 2 / norm0,
            [row["overlap"] for row in group], rtol=1e-8, atol=1e-12,
        )
        np.testing.assert_allclose(
            rates[:, 2] / rates[:, 1],
            [row["gap_ratio"] for row in group], rtol=1e-9, atol=1e-12,
        )
        errors.extend(np.abs(chi_open / saved_chi - 1))
        slow_open.extend(final_modes[:, 1] ** 2)

    slow_open = np.array(slow_open)
    amplitude_ratio = np.array([row["c1_reduction"] for row in rows])
    slow_timed = slow_open * amplitude_ratio ** 2
    return slow_open, slow_timed, {
        "method": "seeded all-open reconstruction and saved terminal amplitude ratios",
        "seed": seed,
        "maximum_relative_baseline_error": float(np.max(errors)),
    }


def terminal_mode_data(sweep):
    """Decompose the terminal error reduction in a common all-open eigenbasis."""
    rows = sweep["results"]
    slow_open, slow_timed, provenance = recover_slow_mode_weights(sweep)
    chi_open = np.array([row["chi_open"] for row in rows])
    chi_timed = np.array([row["chi_timed"] for row in rows])
    gain = chi_open / chi_timed
    np.testing.assert_allclose(gain, [row["gain"] for row in rows], rtol=1e-10)
    for weights, total in ((slow_open, chi_open), (slow_timed, chi_timed)):
        if not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("Terminal mode weights must be finite and nonnegative.")
        if np.any(weights / total > 1 + 1e-8):
            raise ValueError("A squared mode projection exceeds the total terminal error.")
    x = (slow_open - slow_timed) / chi_open
    total_reduction = 1 - 1 / gain
    other_reduction = total_reduction - x
    improved = gain > 1.1
    majority = improved & (x > 0.5 * total_reduction)
    records = []
    for i, row in enumerate(rows):
        records.append({
            "graph": row["graph"], "instance": i % sweep["B"], "N": row["N"],
            "gain": float(gain[i]),
            "chi_open": float(chi_open[i]), "chi_timed": float(chi_timed[i]),
            "slow_open_sq": float(slow_open[i]), "slow_timed_sq": float(slow_timed[i]),
            "slow_mode_reduction": float(x[i]),
            "total_reduction": float(total_reduction[i]),
            "other_mode_reduction": float(other_reduction[i]),
        })
    return {
        "objective": "terminal chi-square divergence",
        "basis": "slowest nonstationary eigenvector of the all-open generator",
        "notation": "'timed' is the best-found timed protocol, written 'optimized' in Fig. 2(b)",
        "r_c_definition": "slow_mode_reduction = (slow_open_sq - slow_timed_sq) / chi_open",
        "r_chi_definition": "total_reduction = (chi_open - chi_timed) / chi_open = 1 - 1 / gain",
        "r_rest_definition": "other_mode_reduction = total_reduction - slow_mode_reduction",
        "reference_line": "r_chi = r_c (no net change in the other modes)",
        "provenance": provenance,
        "summary": {
            "instances": len(rows),
            "gain_above_1p1": int(improved.sum()),
            "slow_mode_more_than_half_of_net_reduction": int(majority.sum()),
            "majority_fraction_among_gain_above_1p1": float(majority.sum() / improved.sum()),
            "minimum_r_c": float(x.min()), "maximum_r_c": float(x.max()),
            "minimum_gain": float(gain.min()), "maximum_gain": float(gain.max()),
        },
        "results": records,
    }
