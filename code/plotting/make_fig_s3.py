"""Fig. S3: the KL-optimized protocols of Fig. 1 and their switching scores G_e(t)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

from common.io_utils import read_json
from common.paths import DATA, FIG
from model.fl_analysis import switching_scores
from model.fl_model import EDGE_LABELS, Q_ACCEL, Q_DELAY, M, Protocol
from plotting.style import panel_label, set_plot_style


def main(formats: tuple[str, ...] = ("pdf",)) -> None:
    """Plot the saved Figure 1 gate schedules and their KL switching scores."""
    results = read_json(DATA / "fig1_kl_optimization.json")
    set_plot_style()
    fig = plt.figure(figsize=(7.15, 5.25))
    gs = fig.add_gridspec(
        2, 2, left=0.095, right=0.94, bottom=0.105, top=0.93, wspace=0.28, hspace=0.30
    )
    gate_cmap = LinearSegmentedColormap.from_list("gate", ["#f3f3f3", "#263f6a"])
    cases = [("acceleration", Q_ACCEL), ("delay", Q_DELAY)]
    for col, (name, q0) in enumerate(cases):
        case = results[name]
        timed = case["timed"]
        proto = Protocol(np.asarray(timed["controls"]), np.asarray(timed["durations"]))
        ymin = case["ymin"]
        boundaries = np.r_[0.0, np.cumsum(proto.durations)]
        _, scores, _ = switching_scores(q0, proto, n=1601, use_kl=True)
        aperture = (proto.stages.T - ymin) / (1.0 - ymin)
        ax_top = fig.add_subplot(gs[0, col])
        im = ax_top.pcolormesh(
            boundaries,
            np.arange(M + 1) + 0.5,
            aperture,
            vmin=0,
            vmax=1,
            cmap=gate_cmap,
        )
        ax_top.set_yticks(np.arange(1, M + 1), EDGE_LABELS)
        ax_top.set_xlabel(r"time $t$")
        ax_top.set_title(f"{name.capitalize()}: gate apertures", pad=3)
        for sw in proto.switches:
            ax_top.axvline(sw, color="white", lw=0.65, alpha=0.9)
        if col == 0:
            ax_top.set_ylabel("edge")
            closed = proto.stages[:, 1] < (1 + ymin) / 2
            transitions = np.flatnonzero(np.diff(closed)) + 1
            for start, end in zip(transitions[:-1], transitions[1:]):
                if not closed[start]:
                    continue
                x0, x1 = boundaries[start], boundaries[end]
                ax_top.add_patch(
                    Rectangle(
                        (x0, 1.52),
                        x1 - x0,
                        0.96,
                        fill=False,
                        ec="#d55e00",
                        lw=1.5,
                        zorder=6,
                    )
                )
                ax_top.annotate(
                    "counter-gating",
                    xy=((x0 + x1) / 2, 2.0),
                    xytext=(0.48, 0.13),
                    textcoords="axes fraction",
                    ha="center",
                    va="center",
                    fontsize=6.9,
                    color="#f2a04f",
                    arrowprops=dict(arrowstyle="->", color="#d55e00", lw=0.8),
                )
        cax = fig.add_axes(
            [
                ax_top.get_position().x1 + 0.007,
                ax_top.get_position().y0,
                0.010,
                ax_top.get_position().height,
            ]
        )
        cb = fig.colorbar(im, cax=cax, ticks=[0, 1])
        cb.ax.set_yticklabels(["high", "open"])
        cb.ax.tick_params(labelsize=6.5, length=2)
        panel_label(ax_top, "(a)" if col == 0 else "(b)")

        ax_bot = fig.add_subplot(gs[1, col])
        scale = np.max(np.abs(scores), axis=1, keepdims=True)
        norm_scores = scores / np.maximum(scale, 1e-15)
        sim = ax_bot.imshow(
            norm_scores,
            aspect="auto",
            origin="lower",
            interpolation="nearest",
            extent=[0, proto.horizon, 0.5, M + 0.5],
            cmap="RdBu_r",
            norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1),
        )
        ax_bot.set_yticks(np.arange(1, M + 1), EDGE_LABELS)
        ax_bot.set_xlabel(r"time $t$")
        ax_bot.set_title(r"KL switching score $G_e/\max_t|G_e|$", pad=3)
        if col == 0:
            ax_bot.set_ylabel("edge")
        for sw in proto.switches:
            ax_bot.axvline(sw, color="0.15", lw=0.55, alpha=0.7)
        cax2 = fig.add_axes(
            [
                ax_bot.get_position().x1 + 0.007,
                ax_bot.get_position().y0,
                0.010,
                ax_bot.get_position().height,
            ]
        )
        cb2 = fig.colorbar(sim, cax=cax2, ticks=[-1, 0, 1])
        cb2.ax.tick_params(labelsize=6.5, length=2)
        panel_label(ax_bot, "(c)" if col == 0 else "(d)")

    for ext in formats:
        fig.savefig(FIG / f"figS_pmp.{ext}", dpi=400 if ext == "png" else None)
    plt.close(fig)


if __name__ == "__main__":
    main()
