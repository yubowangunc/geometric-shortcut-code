"""Slowest all-open mode of the bottleneck networks of Fig. 2(a).

Rebuilds the random-graph instances of simulation/random_graphs.py from the same
random stream and, for the two-module (bottleneck) ensembles, tests whether the
slowest mode separates the two modules. Prints the numbers quoted in the SM.
"""

import networkx as nx
import numpy as np

from common.io_utils import read_json
from common.paths import DATA
from common.sweep_lib import all_open_spectrum, build_instances

INSTANCES = 30
# (N, mean degrees of the two Erdos-Renyi ensembles, (p_in, p_out) of the bottleneck ensemble),
# in the order in which simulation/random_graphs.py draws them.
SPECS = [(8, (3, 5), (0.8, 0.08)), (12, (3, 6), (0.7, 0.04)), (20, (3, 8), (0.5, 0.02))]


def connected(draw, rng):
    """Redraw until the graph is connected."""
    while True:
        graph = draw(int(rng.integers(1e9)))
        if nx.is_connected(graph):
            return graph


def mode_statistics(mode, pi, half):
    """Sign separation and module-averaged weight of a mode given in the ratio coordinate."""
    first, second = mode[:half], mode[half:]
    separated = (np.all(first > 0) and np.all(second < 0)) or (np.all(first < 0) and np.all(second > 0))
    weights = pi[:half], pi[half:]
    means = [w @ part / w.sum() for w, part in zip(weights, (first, second))]
    averaged = sum(w.sum() * m**2 for w, m in zip(weights, means))
    return bool(separated), float(averaged / (pi @ mode**2))


def main():
    saved = iter(read_json(DATA / "fig2_random_graphs.json"))
    rng = np.random.default_rng(21)
    total = 0
    for n, degrees, (p_in, p_out) in SPECS:
        half = n // 2
        ensembles = [
            *[(False, lambda seed, k=k: nx.gnp_random_graph(n, k / (n - 1), seed=seed)) for k in degrees],
            (True, lambda seed: nx.stochastic_block_model(
                [half, n - half], [[p_in, p_out], [p_out, p_in]], seed=seed)),
        ]
        for bottleneck, draw in ensembles:
            gap_ratios, separated, shares, bridges = [], [], [], []
            for _ in range(INSTANCES):
                graph = connected(draw, rng)
                edges = [tuple(edge) for edge in graph.edges()]
                energies = rng.normal(0, 1, n)
                offsets = rng.normal(0, 0.5, len(edges))
                rng.dirichlet(np.ones(n))  # initial distribution; drawn to keep the random stream aligned
                generators, pi, _ = build_instances(n, edges, energies[None], offsets[None])
                rates, vectors = all_open_spectrum(generators)
                gap_ratios.append(rates[0, 2] / rates[0, 1])
                flag, share = mode_statistics(vectors[0, :, 1] / np.sqrt(pi[0]), pi[0], half)
                separated.append(flag)
                shares.append(share)
                bridges.append(sum((i < half) != (j < half) for i, j in edges))
            # The rebuilt instances must be the ones used in the saved sweep.
            assert np.allclose(gap_ratios, next(saved)["gap_ratio"], rtol=1e-8)
            if bottleneck:
                total += sum(separated)
                print(f"N={n} bottleneck: slowest mode has opposite signs on the two modules in "
                      f"{sum(separated)}/{INSTANCES} instances; median module-averaged weight "
                      f"{np.median(shares):.2f}; edges between modules: median {np.median(bridges):g}, "
                      f"range {min(bridges)}-{max(bridges)}")
    print(f"all bottleneck instances: {total}/{3 * INSTANCES}")


if __name__ == "__main__":
    main()
