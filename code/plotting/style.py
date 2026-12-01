"""Shared figure style, panel labels, and the six-state network drawing."""

import matplotlib as mpl

mpl.use("Agg")  # Save figures without opening a window.

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from model.fl_model import EDGE_LABELS, EDGES, N


def set_plot_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIX Two Text", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.4,
            "axes.labelsize": 8.4,
            "axes.titlesize": 9.0,
            "legend.fontsize": 7.1,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.11,
        1.07,
        label,
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=10,
        va="top",
    )


def draw_network(ax: plt.Axes) -> None:
    # Node layout matched to the clean reference panel (grey nodes, blue gate marks).
    pos = {
        0: (-1.18, 0.02),  # 1  (left)
        1: (-0.30, 1.02),  # 2  (top-left)
        2: (0.70, 0.78),  # 3  (top-right)
        3: (0.05, -0.18),  # 4  (centre)
        4: (-0.62, -1.02),  # 5  (bottom-left)
        5: (1.20, -0.92),  # 6  (bottom-right)
    }
    # per-edge label placement: (fractional position along edge, perpendicular offset)
    label_spec = {
        0: (0.50, 0.135),  # e1  1-2
        1: (0.50, 0.150),  # e2  2-3
        2: (0.38, 0.165),  # e3  2-4
        3: (0.44, -0.185),  # e4  4-5  (below)
        4: (0.48, 0.175),  # e5  3-6
        5: (0.50, -0.150),  # e6  1-5  (left/below)
        6: (0.52, -0.175),  # e7  4-6
        7: (0.50, -0.170),  # e8  5-6  (below)
    }
    gate_blue = "#1f6fb2"

    def gate_marks(x0, y0, x1, y1):
        """draw two short blue bars (a 'gate' symbol) centred on the edge midpoint,
        oriented perpendicular to the edge."""
        mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        ex, ey = x1 - x0, y1 - y0
        L = np.hypot(ex, ey)
        ux, uy = ex / L, ey / L  # along edge
        px, py = -uy, ux  # perpendicular
        half = 0.105  # half-length of each bar
        sep = 0.070  # half-separation between the two bars
        for s in (-sep, sep):
            cx, cy = mx + ux * s, my + uy * s
            ax.plot(
                [cx - px * half, cx + px * half],
                [cy - py * half, cy + py * half],
                color=gate_blue,
                lw=1.8,
                solid_capstyle="round",
                zorder=6,
            )

    # edges + gate marks + labels
    for e, (i, j) in enumerate(EDGES):
        x0, y0 = pos[i]
        x1, y1 = pos[j]
        ax.plot(
            [x0, x1], [y0, y1], color="0.55", lw=1.9, zorder=1, solid_capstyle="round"
        )
        gate_marks(x0, y0, x1, y1)
        # label
        ex, ey = x1 - x0, y1 - y0
        L = np.hypot(ex, ey)
        ux, uy = ex / L, ey / L
        px, py = -uy, ux
        frac, perp = label_spec[e]
        lx = x0 + ex * frac + px * perp
        ly = y0 + ey * frac + py * perp
        ax.text(
            lx,
            ly,
            EDGE_LABELS[e],
            fontsize=8.2,
            ha="center",
            va="center",
            color="0.15",
            zorder=5,
        )

    # nodes: light grey fill, black outline (uniform, like the reference)
    for i in range(N):
        ax.add_patch(
            Circle(
                pos[i],
                radius=0.255,
                facecolor="#ededed",
                edgecolor="black",
                lw=1.6,
                zorder=4,
            )
        )
        ax.text(
            *pos[i],
            str(i + 1),
            ha="center",
            va="center",
            fontsize=11.5,
            color="black",
            zorder=5,
        )

    # legend key: two blue bars + "gate y_e(t)", top-left
    kx, ky = -1.45, 1.36
    for s in (-0.034, 0.034):
        ax.plot(
            [kx + s, kx + s],
            [ky - 0.090, ky + 0.090],
            color=gate_blue,
            lw=1.8,
            solid_capstyle="round",
            zorder=6,
        )
    ax.text(
        kx + 0.17,
        ky,
        r"gate $y_e(t)$",
        color=gate_blue,
        fontsize=9.0,
        ha="left",
        va="center",
        zorder=6,
    )

    ax.set_xlim(-1.55, 1.62)
    ax.set_ylim(-1.38, 1.60)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Barrier-gated reversible network", pad=1)
