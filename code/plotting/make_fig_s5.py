"""Plot the distribution of arrival-time savings in the randomized robustness sweeps."""

import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

from common.io_utils import read_json
from common.paths import DATA, FIG
from plotting.style import set_plot_style

import matplotlib.pyplot as plt


def make_figure(results):
    """Use shared axes to show the fraction of instances reaching each saving."""
    set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.117, right=0.978, bottom=0.19, top=0.88, wspace=0.13)
    panels = (
        ("Initial probabilities", results["initial_probabilities"], "alpha", r"\alpha"),
        ("State energies", results["state_energies"], "sigma_E", r"\sigma_E"),
    )
    colors = ("#B74431", "#255D93", "#13796F")
    styles = ("-", "--", "-.")
    threshold = results["time_saving_threshold"]
    max_saving = max(max(group["saving_gamma1"]) for _, groups, _, _ in panels for group in groups)
    x_max = max(1.0, np.ceil(max_saving + 0.05))

    for index, (ax, (title, groups, key, symbol)) in enumerate(zip(axes, panels, strict=True)):
        ax.axvline(threshold, color="0.45", lw=0.8, ls=":")
        for group, color, style in zip(groups, colors, styles, strict=True):
            savings = np.asarray(group["saving_gamma1"])
            distinct, first = np.unique(np.sort(savings), return_index=True)
            fraction = (len(savings) - first) / len(savings)
            label = "$" + rf"{symbol}={group[key]:g}$"
            ax.step(
                np.r_[0, distinct, x_max], np.r_[1, fraction, 0], where="pre",
                lw=1.65, color=color, linestyle=style, label=label,
            )
            ax.scatter(threshold, group["summary"]["fraction_at_least_half"], color=color,
                       s=16, zorder=4, edgecolors="white", linewidths=0.45)
        ax.set_title(title, loc="center")
        ax.set_title(f"({chr(ord('a') + index)})", loc="left", fontweight="bold")
        ax.set_xlim(0, x_max)
        ax.set_ylim(0, 1.025)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0, symbol=""))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.set_xticks([threshold], labels=[f"{threshold:g}"], minor=True)
        ax.grid(axis="y", color="0.91", linewidth=0.65)
        ax.tick_params(direction="out")
        ax.tick_params(axis="x", which="minor", labelsize=7.3, length=3)
        ax.legend(frameon=False, loc="upper right")

    axes[0].set_ylabel("Fraction of instances (%)")
    fig.supxlabel(r"Arrival-time saving, $\gamma_1\Delta t$", y=0.038, fontsize=9)
    return fig


def main():
    fig = make_figure(read_json(DATA / "figS5_robustness.json"))
    FIG.mkdir(parents=True, exist_ok=True)
    output = FIG / "figS_robustness.pdf"
    fig.savefig(output)
    plt.close(fig)
    print("Saved Figure S5 to", output)


if __name__ == "__main__":
    main()
