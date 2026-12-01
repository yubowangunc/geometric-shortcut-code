"""Fig. S2: slow-mode fraction and same-state rate ratio along the chi-square reference protocols."""

import matplotlib.pyplot as plt
import numpy as np

from common.paths import FIG
from model.fl_analysis import modal_geometry_data
from model.fl_model import (
    PROTO_ACCEL,
    PROTO_DELAY,
    Q_ACCEL,
    Q_DELAY,
    Y_STATIC_ACCEL,
    Y_STATIC_DELAY,
    YMIN_ACCEL,
    YMIN_DELAY,
)
from plotting.style import panel_label, set_plot_style


def main() -> None:
    """Show the local sacrifice and the modal reward behind festina lente relaxation."""
    set_plot_style()
    acc = modal_geometry_data(
        Q_ACCEL, PROTO_ACCEL, YMIN_ACCEL, Y_STATIC_ACCEL, maximize=False, n=1001
    )
    dec = modal_geometry_data(
        Q_DELAY, PROTO_DELAY, YMIN_DELAY, Y_STATIC_DELAY, maximize=True, n=1001
    )
    fig = plt.figure(figsize=(7.15, 4.65))
    gs = fig.add_gridspec(
        2, 2, left=0.09, right=0.985, bottom=0.11, top=0.94, wspace=0.28, hspace=0.36
    )
    colors = {"extreme": "#565656", "static": "#3b6fb6", "gate": "#c23b22"}

    ax = fig.add_subplot(gs[0, 0])
    ax.semilogy(
        acc["times"],
        np.maximum(acc["slow_extreme"], 1e-12),
        color=colors["extreme"],
        ls=(0, (4, 2)),
        label="all open",
    )
    ax.semilogy(
        acc["times"],
        np.maximum(acc["slow_static"], 1e-12),
        color=colors["static"],
        ls=(0, (1.5, 1.5)),
        label="optimized static",
    )
    ax.semilogy(
        acc["times"],
        np.maximum(acc["slow_gated"], 1e-12),
        color=colors["gate"],
        lw=1.9,
        label="timed gating",
    )
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"slow-mode fraction $|\langle u_1|q\rangle|^2/\langle q|q\rangle$")
    ax.set_title("Acceleration: control evacuates the slow mode")
    ax.legend(frameon=False, loc="best", fontsize=6.7)
    panel_label(ax, "(a)")

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(acc["times"], acc["rate_ratio"], color=colors["gate"], lw=1.6)
    ax.axhline(1.0, color="0.35", lw=0.8, ls="--")
    bounds = np.r_[0.0, np.cumsum(PROTO_ACCEL.durations)]
    ax.axvspan(bounds[3], bounds[4], color="#d55e00", alpha=0.09, lw=0)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"$\gamma_{\rm eff}[y(t)]/\gamma_{\rm eff}[y=1]$")
    ax.set_title("Every instant is no steeper than all-open")
    ax.text(
        0.96,
        0.10,
        "local sacrifice",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.0,
        color="#9b3f00",
    )
    panel_label(ax, "(b)")

    ax = fig.add_subplot(gs[1, 0])
    ax.semilogy(
        dec["times"],
        np.maximum(dec["slow_extreme"], 1e-14),
        color=colors["extreme"],
        ls=(0, (4, 2)),
        label="all high",
    )
    ax.semilogy(
        dec["times"],
        np.maximum(dec["slow_static"], 1e-14),
        color=colors["static"],
        ls=(0, (1.5, 1.5)),
        label="optimized static",
    )
    ax.semilogy(
        dec["times"],
        np.maximum(dec["slow_gated"], 1e-14),
        color=colors["gate"],
        lw=1.9,
        label="timed gating",
    )
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"slow-mode fraction $|\langle u_1|q\rangle|^2/\langle q|q\rangle$")
    ax.set_title("Deceleration: control injects the slow mode")
    ax.legend(frameon=False, loc="best", fontsize=6.7)
    panel_label(ax, "(c)")

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(dec["times"], dec["rate_ratio"], color=colors["gate"], lw=1.6)
    ax.axhline(1.0, color="0.35", lw=0.8, ls="--")
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"$\gamma_{\rm eff}[y(t)]/\gamma_{\rm eff}[y=y_{\min}]$")
    ax.set_title("The dual protocol relaxes locally faster")
    ymax = max(1.1, min(8.0, 1.08 * float(np.max(dec["rate_ratio"]))))
    ax.set_ylim(0.92, ymax)
    ax.text(
        0.96,
        0.88,
        "local sacrifice",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        color="#9b3f00",
    )
    panel_label(ax, "(d)")

    for ext in ("pdf",):
        fig.savefig(
            FIG / f"figS_modal_geometry.{ext}", dpi=400 if ext == "png" else None
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
