"""SI Table S7 and the network statistics quoted in the Supplemental Material.

Reads the saved network sweeps and prints the table rows and the summary of the
terminal slow-mode decomposition of Fig. 2(b).
"""

import numpy as np

from analysis.fig2_analysis import terminal_mode_data
from common.io_utils import read_json
from common.paths import DATA


def table_rows(sweep, random_graphs):
    """One row per ensemble: fraction with gain > 1.1, median gain, savings, sign flips."""
    rows = []
    for n in (3, 4, 5, 6):
        selected = [r for r in sweep["results"] if r["N"] == n]
        rows.append({
            "ensemble": f"N={n}, all {len({r['graph'] for r in selected})} graphs",
            "frac_gt_1p1": float(np.mean([r["gain"] > 1.1 for r in selected])),
            "gain_median": float(np.median([r["gain"] for r in selected])),
            "dt_median": float(np.median([r["dt_g1"] for r in selected])),
            "dt_p90": float(np.percentile([r["dt_g1"] for r in selected], 90)),
            "c1_flip": float(np.mean([r["c1_sign_flip"] for r in selected])),
        })
    for row in random_graphs:
        rows.append({"ensemble": f"N={row['N']}, {row['ensemble']}",
                     **{k: row[k] for k in ("frac_gt_1p1", "gain_median", "dt_median", "dt_p90", "c1_flip")}})
    return rows


def main():
    sweep = read_json(DATA / "fig2_topology_sweep.json")
    random_graphs = read_json(DATA / "fig2_random_graphs.json")
    print("ensemble | >1.1 | median gain | median dt*gamma1 | 90th pct | c1 sign flip")
    for row in table_rows(sweep, random_graphs):
        print("%-22s | %3.0f%% | %8.3g | %.2f | %.2f | %3.0f%%" % (
            row["ensemble"], 100 * row["frac_gt_1p1"], row["gain_median"],
            row["dt_median"], row["dt_p90"], 100 * row["c1_flip"]))
    print("terminal slow-mode decomposition:", terminal_mode_data(sweep)["summary"])


if __name__ == "__main__":
    main()
