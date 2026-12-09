"""Draw the two-panel Figure 2 from the saved network ensembles.

(a) Arrival-time saving distributions for exhaustive and random graph samples.
(b) Slowest-mode reduction r_c against total reduction r_chi of the terminal chi-square,
    both divided by the all-open terminal chi-square.
"""

import hashlib

import matplotlib
import numpy as np
from common.paths import DATA, FIG

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis.fig2_analysis import terminal_mode_data
from common.io_utils import read_json, write_json


def set_plot_style():
    """Set font families and sizes for Figure 2."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIX Two Text", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 7.8,
            "axes.labelsize": 8.0,
            "legend.fontsize": 6.4,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
        }
    )


def plabel(ax, s):
    ax.text(
        -0.17, 1.08, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="top"
    )


def plot_saving_distributions(ax, sw, rg):
    """Figure 2(a): plot arrival-time saving quantiles from the full sweeps."""
    # ---------------- (a) arrival-time saving distributions ----------------
    groups = []
    for N in [3, 4, 5, 6]:
        groups.append(
            (
                r"$N{=}%d$" % N,
                np.array([r["dt_g1"] for r in sw if r["N"] == N]),
                "#7b2cbf",
                "all graphs",
            )
        )
    col = {
        "ER <k>=3": "#e76f51",
        "ER <k>=5": "#f4a261",
        "ER <k>=6": "#f4a261",
        "ER <k>=8": "#f4a261",
        "SBM bottleneck": "#2a9d8f",
    }
    lab = {
        "ER <k>=3": "ER sparse",
        "ER <k>=5": "ER dense",
        "ER <k>=6": "ER dense",
        "ER <k>=8": "ER dense",
        "SBM bottleneck": "bottleneck",
    }
    for rec in rg:
        groups.append(
            (
                r"$N{=}%d$" % rec["N"],
                np.array(rec["dt"]),
                col[rec["ensemble"]],
                lab[rec["ensemble"]],
            )
        )
    seen = set()
    for x, (name, dts, color, legend) in enumerate(groups):
        p25, p50, p75, p90 = np.percentile(dts, [25, 50, 75, 90])
        ax.plot(
            [x, x], [p25, p75], color=color, lw=3.2, solid_capstyle="butt", alpha=0.85
        )
        ax.plot([x, x], [p75, p90], color=color, lw=1.0)
        ax.plot(x, p50, "o", color="white", mec=color, mew=1.3, ms=4.6, zorder=4)
        ax.plot(x, p90, "^", color=color, ms=4.0, zorder=4, label=None)
        if legend not in seen:
            ax.plot([], [], "s", color=color, label=legend)
            seen.add(legend)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], rotation=60, fontsize=6.0)
    ax.set_ylabel(r"arrival-time saving $\Delta t\,\gamma_1$")
    ax.set_ylim(-0.2, 10.2)
    ax.axhline(0, color="0.6", lw=0.6)
    ax.legend(
        frameon=False, loc="upper left", ncol=2, handletextpad=0.3, columnspacing=0.8
    )
    ax.text(
        0.98,
        0.97,
        "circle: median; bar: 25–75%;\ntriangle: 90th percentile",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.0,
        bbox=dict(facecolor="white", edgecolor="none", pad=2.0),
        zorder=10,
    )
    ax.axvline(3.5, color="0.8", lw=0.6, ls=":")
    ax.axvline(6.5, color="0.8", lw=0.6, ls=":")
    ax.axvline(9.5, color="0.8", lw=0.6, ls=":")
    plabel(ax, "(a)")


def plot_slow_mode_share(ax, modes):
    """Figure 2(b): slowest-mode reduction r_c against total reduction r_chi."""
    r_c = np.array([r["slow_mode_reduction"] for r in modes["results"]])
    r_chi = np.array([r["total_reduction"] for r in modes["results"]])
    ax.scatter(
        r_c,
        r_chi,
        color="#287b9a",
        s=5,
        alpha=0.40,
        edgecolor="none",
        rasterized=True,
        zorder=2,
    )
    # On the dashed line r_chi = r_c the other modes have no net effect.
    ax.plot([0, 1], [0, 1], color="0.18", lw=1.1, ls=(0, (4, 2.5)), zorder=3)
    ax.set_xlabel(
        r"$[\,|c_{1,\rm open}|^2-|c_{1,\rm optimized}|^2\,]/\chi^2_{\rm open}$"
    )
    ax.set_ylabel(r"$[\,\chi^2_{\rm open}-\chi^2_{\rm optimized}\,]/\chi^2_{\rm open}$")
    ax.set_xlim(min(-0.04, float(r_c.min()) - 0.04), 1.04)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xticks(np.r_[-0.1, np.arange(0, 1.01, 0.2)])
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.axvline(0, color="0.8", lw=0.6, zorder=0)
    ax.axhline(0, color="0.8", lw=0.6, zorder=0)
    plabel(ax, "(b)")


def main(output_stem="fig2_generality"):
    """Generate Figure 2 from existing results without rerunning sweep optimization."""
    FIG.mkdir(parents=True, exist_ok=True)
    source = DATA / "fig2_topology_sweep.json"
    sweep = read_json(source)
    modes = terminal_mode_data(sweep)
    modes["provenance"]["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    write_json(DATA / "fig2_terminal_modes.json", modes)
    random_graphs = read_json(DATA / "fig2_random_graphs.json")
    set_plot_style()
    fig = plt.figure(figsize=(7.15, 3.05))
    grid = fig.add_gridspec(
        1, 2, left=0.075, right=0.98, bottom=0.24, top=0.90, wspace=0.36,
        width_ratios=(1.0, 1.18),
    )
    plot_saving_distributions(fig.add_subplot(grid[0, 0]), sweep["results"], random_graphs)
    plot_slow_mode_share(fig.add_subplot(grid[0, 1]), modes)
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/{output_stem}.{ext}", dpi=400 if ext == "png" else None)
    print("Figure 2 written; terminal-mode decomposition:", modes["summary"])

    plt.close(fig)


if __name__ == "__main__":
    main()
