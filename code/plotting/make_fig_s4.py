"""Fig. S4: terminal chi-square gains across final times, from data/figS4_horizon_sweep.json (simulation/sweep_horizon.py)."""

import matplotlib.pyplot as plt
import numpy as np

from common.io_utils import read_json
from common.paths import DATA, FIG
from plotting.style import panel_label, set_plot_style


def make_figure(horizon: dict[str, object]) -> None:
    """Plot independently reoptimized finite-horizon gains."""
    set_plot_style()
    fig = plt.figure(figsize=(7.15, 4.55))
    gs = fig.add_gridspec(
        2, 2, left=0.085, right=0.985, bottom=0.105, top=0.94, wspace=0.28, hspace=0.34
    )
    colors = {"acc": "#c23b22", "dec": "#3b6fb6"}

    acc = horizon["acceleration"]
    dec = horizon["deceleration"]
    acc_records = [r for r in acc["records"] if r["T"] <= 3.0 + 1e-12]
    dec_records = [r for r in dec["records"] if r["T"] <= 6.0 + 1e-12]

    panels = [
        (
            fig.add_subplot(gs[0, 0]),
            acc_records,
            "gain_extreme",
            colors["acc"],
            "Acceleration",
            "gain over all-open",
            True,
            acc["headline_exact"],
        ),
        (
            fig.add_subplot(gs[0, 1]),
            dec_records,
            "gain_extreme",
            colors["dec"],
            "Deceleration",
            "gain over all-high",
            True,
            dec["headline_exact"],
        ),
        (
            fig.add_subplot(gs[1, 0]),
            acc_records,
            "gain_static",
            colors["acc"],
            "Acceleration",
            "gain over optimized static",
            True,
            acc["headline_exact"],
        ),
        (
            fig.add_subplot(gs[1, 1]),
            dec_records,
            "gain_static",
            colors["dec"],
            "Deceleration",
            "gain over optimized static",
            False,
            dec["headline_exact"],
        ),
    ]
    for k, (ax, records, field, color, title, ylabel, logy, exact) in enumerate(panels):
        x = np.array([r["T"] for r in records], dtype=float)
        y = np.array([r[field] for r in records], dtype=float)
        ax.plot(
            x,
            y,
            marker="o",
            ms=3.2,
            lw=1.35,
            color=color,
            label="20-slice reoptimization",
        )
        exact_gain = exact[field]
        ax.plot(
            exact["T"],
            exact_gain,
            marker="*",
            ms=9.0,
            linestyle="none",
            color="black",
            label=r"refined $\chi^2$ reference",
            zorder=5,
        )
        ax.axhline(1.0, color="0.35", lw=0.75, ls="--")
        ax.axvline(exact["T"], color="0.72", lw=0.7, ls=":")
        if logy:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0.94, max(3.05, 1.08 * np.max(y)))
        ax.set_xlabel(r"target time $T$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.tick_params(direction="out")
        panel_label(ax, f"({chr(ord('a') + k)})")
    panels[2][0].legend(frameon=False, loc="upper left", fontsize=6.8)
    for ext in ("pdf",):
        fig.savefig(FIG / f"figS_horizon.{ext}", dpi=400 if ext == "png" else None)
    plt.close(fig)


def main() -> None:
    make_figure(read_json(DATA / "figS4_horizon_sweep.json"))


if __name__ == "__main__":
    main()
