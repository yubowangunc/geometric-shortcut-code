"""Publication figure builders."""
from __future__ import annotations

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Circle, Patch, Rectangle

from fl_analysis import modal_geometry_data, switching_scores
from fl_dynamics import controls_at_times, sample_protocol, sample_static
from fl_model import (
    EDGES, EDGE_LABELS, E, M, N, PI, PROTO_ACCEL, PROTO_DELAY, Q_ACCEL,
    Q_DELAY, T_ACCEL, T_DELAY, YMIN_ACCEL, YMIN_DELAY, Y_STATIC_ACCEL,
    Y_STATIC_DELAY,
)
from fl_paths import FIGDIR


def _set_plot_style() -> None:
    mpl.rcParams.update({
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
    })


def _panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.11, 1.07, label, transform=ax.transAxes, fontweight="bold",
            fontsize=10, va="top")


def draw_network(ax: plt.Axes) -> None:
    # Node layout matched to the clean reference panel (grey nodes, blue gate marks).
    pos = {
        0: (-1.18, 0.02),   # 1  (left)
        1: (-0.30, 1.02),   # 2  (top-left)
        2: (0.70, 0.78),    # 3  (top-right)
        3: (0.05, -0.18),   # 4  (centre)
        4: (-0.62, -1.02),  # 5  (bottom-left)
        5: (1.20, -0.92),   # 6  (bottom-right)
    }
    # per-edge label placement: (fractional position along edge, perpendicular offset)
    label_spec = {
        0: (0.50,  0.135),  # e1  1-2
        1: (0.50,  0.150),  # e2  2-3
        2: (0.38,  0.165),  # e3  2-4
        3: (0.44, -0.185),  # e4  4-5  (below)
        4: (0.48,  0.175),  # e5  3-6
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
        ux, uy = ex / L, ey / L          # along edge
        px, py = -uy, ux                 # perpendicular
        half = 0.105                     # half-length of each bar
        sep = 0.070                      # half-separation between the two bars
        for s in (-sep, sep):
            cx, cy = mx + ux * s, my + uy * s
            ax.plot([cx - px * half, cx + px * half],
                    [cy - py * half, cy + py * half],
                    color=gate_blue, lw=1.8, solid_capstyle="round", zorder=6)

    # edges + gate marks + labels
    for e, (i, j) in enumerate(EDGES):
        x0, y0 = pos[i]; x1, y1 = pos[j]
        ax.plot([x0, x1], [y0, y1], color="0.55", lw=1.9, zorder=1,
                solid_capstyle="round")
        gate_marks(x0, y0, x1, y1)
        # label
        mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        ex, ey = x1 - x0, y1 - y0
        L = np.hypot(ex, ey); ux, uy = ex / L, ey / L; px, py = -uy, ux
        frac, perp = label_spec[e]
        lx = x0 + ex * frac + px * perp
        ly = y0 + ey * frac + py * perp
        ax.text(lx, ly, EDGE_LABELS[e], fontsize=8.2, ha="center", va="center",
                color="0.15", zorder=5)

    # nodes: light grey fill, black outline (uniform, like the reference)
    for i in range(N):
        ax.add_patch(Circle(pos[i], radius=0.255, facecolor="#ededed",
                            edgecolor="black", lw=1.6, zorder=4))
        ax.text(*pos[i], str(i + 1), ha="center", va="center", fontsize=11.5,
                color="black", zorder=5)

    # legend key: two blue bars + "gate y_e(t)", top-left
    kx, ky = -1.45, 1.36
    for s in (-0.034, 0.034):
        ax.plot([kx + s, kx + s], [ky - 0.090, ky + 0.090],
                color=gate_blue, lw=1.8, solid_capstyle="round", zorder=6)
    ax.text(kx + 0.17, ky, r"gate $y_e(t)$", color=gate_blue, fontsize=9.0,
            ha="left", va="center", zorder=6)

    ax.set_xlim(-1.55, 1.62)
    ax.set_ylim(-1.38, 1.60)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Barrier-gated reversible network", pad=1)


def make_main_figure(metrics: dict[str, object]) -> None:
    """Principle-first figure: greedy descent, counter-gating, and the dual effect."""
    del metrics
    _set_plot_style()
    fig = plt.figure(figsize=(7.15, 5.35))
    gs = fig.add_gridspec(2, 2, left=0.075, right=0.985, bottom=0.095, top=0.955,
                          wspace=0.30, hspace=0.37)
    ax_a = fig.add_subplot(gs[0, 0])
    draw_network(ax_a)
    _panel_label(ax_a, "(a)")

    colors = {"extreme": "#565656", "static": "#3b6fb6", "gate": "#c23b22"}
    styles = {"extreme": (0, (4, 2)), "static": (0, (1.5, 1.5)), "gate": "-"}

    ax_b = fig.add_subplot(gs[0, 1])
    t, q_gate = sample_protocol(Q_ACCEL, PROTO_ACCEL)
    _, q_open = sample_static(Q_ACCEL, np.ones(M), T_ACCEL)
    _, q_static = sample_static(Q_ACCEL, Y_STATIC_ACCEL, T_ACCEL)
    for key, qs, label, lw in [
        ("extreme", q_open, "all open (steepest)", 1.6),
        ("static", q_static, "optimized static", 1.8),
        ("gate", q_gate, "timed gating", 2.2),
    ]:
        ax_b.semilogy(t, np.einsum("ij,ij->i", qs, qs), color=colors[key],
                      ls=styles[key], lw=lw, label=label)
    sw = np.r_[0.0, np.cumsum(PROTO_ACCEL.durations)]
    ax_b.axvspan(sw[3], sw[4], color="#d55e00", alpha=0.09, lw=0)
    for switch in PROTO_ACCEL.switches:
        ax_b.axvline(switch, color="0.72", lw=0.50)
    ax_b.set_xlabel(r"time $t$")
    ax_b.set_ylabel(r"$\chi^2[p(t)\Vert\pi]$")
    ax_b.set_title("Slow is fast: steepest is not fastest")
    ax_b.legend(frameon=False, loc="lower left")
    ax_b.text(0.97, 0.94, r"$130\times$ vs all-open" "\n" r"$7.05\times$ vs static",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=7.6)
    ax_b.text(0.97, 0.51, "locally slower\nthan all-open",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=7.0,
              color="#9b3f00")
    _panel_label(ax_b, "(b)")

    ax_c = fig.add_subplot(gs[1, 0])
    t_ctrl = np.linspace(0.0, T_ACCEL, 1201)
    controls = controls_at_times(PROTO_ACCEL, t_ctrl)
    aperture = (controls - YMIN_ACCEL) / (1.0 - YMIN_ACCEL)
    gate_cmap = LinearSegmentedColormap.from_list("main_gate", ["#f3f3f3", "#263f6a"])
    ax_c.imshow(aperture.T, aspect="auto", origin="lower", interpolation="nearest",
                extent=[0, T_ACCEL, 0.5, M + 0.5], vmin=0, vmax=1,
                cmap=gate_cmap)
    ax_c.set_yticks(np.arange(1, M + 1), EDGE_LABELS)
    ax_c.set_xlabel(r"time $t$")
    ax_c.set_ylabel("edge")
    ax_c.set_title("Counter-gating: the fast route reverses a gate")
    for switch in PROTO_ACCEL.switches:
        ax_c.axvline(switch, color="white", lw=0.55, alpha=0.85)
    x0, x1 = sw[3], sw[4]
    ax_c.add_patch(Rectangle((x0, 1.52), x1 - x0, 0.96, fill=False,
                             ec="#d55e00", lw=1.6, zorder=6))
    ax_c.annotate("counter-gate\n(open $\\to$ high $\\to$ open)",
                  xy=((x0 + x1) / 2, 2.0), xycoords="data",
                  xytext=(0.44, 0.12), textcoords="axes fraction",
                  ha="center", va="center", fontsize=7.0, color="#9b3f00",
                  arrowprops=dict(arrowstyle="->", lw=0.9, color="#d55e00"))
    legend = [Patch(facecolor="#263f6a", edgecolor="none", label="open"),
              Patch(facecolor="#f3f3f3", edgecolor="0.6", label="high barrier")]
    ax_c.legend(handles=legend, frameon=False, loc="upper left", ncol=2,
                handlelength=1.0, columnspacing=0.8, fontsize=6.8)
    _panel_label(ax_c, "(c)")

    ax_d = fig.add_subplot(gs[1, 1])
    t, q_gate = sample_protocol(Q_DELAY, PROTO_DELAY)
    _, q_high = sample_static(Q_DELAY, np.full(M, YMIN_DELAY), T_DELAY)
    _, q_static = sample_static(Q_DELAY, Y_STATIC_DELAY, T_DELAY)
    for key, qs, label, lw in [
        ("extreme", q_high, "all high (steepest)", 1.6),
        ("static", q_static, "optimized static", 1.8),
        ("gate", q_gate, "timed gating", 2.2),
    ]:
        ax_d.semilogy(t, np.einsum("ij,ij->i", qs, qs), color=colors[key],
                      ls=styles[key], lw=lw, label=label)
    for switch in PROTO_DELAY.switches:
        ax_d.axvline(switch, color="0.72", lw=0.50)
    ax_d.set_xlabel(r"time $t$")
    ax_d.set_ylabel(r"$\chi^2[p(t)\Vert\pi]$")
    ax_d.set_title("Dual: locally faster, globally slower")
    ax_d.legend(frameon=False, loc="lower left")
    ax_d.text(0.97, 0.94, r"$2.67\times10^3$ vs all-high" "\n" r"$1.76\times$ vs static",
              transform=ax_d.transAxes, ha="right", va="top", fontsize=7.6)
    _panel_label(ax_d, "(d)")

    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"fig1_main.{ext}", dpi=400 if ext == "png" else None)
    plt.close(fig)


def make_horizon_figure(horizon: dict[str, object]) -> None:
    """Plot independently reoptimized finite-horizon gains."""
    _set_plot_style()
    fig = plt.figure(figsize=(7.15, 4.55))
    gs = fig.add_gridspec(2, 2, left=0.085, right=0.985, bottom=0.105, top=0.94,
                          wspace=0.28, hspace=0.34)
    colors = {"acc": "#c23b22", "dec": "#3b6fb6"}

    acc = horizon["acceleration"]
    dec = horizon["deceleration"]
    acc_records = [r for r in acc["records"] if r["T"] <= 3.0 + 1e-12]
    dec_records = [r for r in dec["records"] if r["T"] <= 6.0 + 1e-12]

    panels = [
        (fig.add_subplot(gs[0, 0]), acc_records, "gain_extreme", colors["acc"],
         "Acceleration", "gain over all-open", True, acc["headline_exact"]),
        (fig.add_subplot(gs[0, 1]), dec_records, "gain_extreme", colors["dec"],
         "Deceleration", "gain over all-high", True, dec["headline_exact"]),
        (fig.add_subplot(gs[1, 0]), acc_records, "gain_static", colors["acc"],
         "Acceleration", "gain over optimized static", True, acc["headline_exact"]),
        (fig.add_subplot(gs[1, 1]), dec_records, "gain_static", colors["dec"],
         "Deceleration", "gain over optimized static", False, dec["headline_exact"]),
    ]
    for k, (ax, records, field, color, title, ylabel, logy, exact) in enumerate(panels):
        x = np.array([r["T"] for r in records], dtype=float)
        y = np.array([r[field] for r in records], dtype=float)
        ax.plot(x, y, marker="o", ms=3.2, lw=1.35, color=color,
                label="20-slice reoptimization")
        exact_gain = exact[field]
        ax.plot(exact["T"], exact_gain, marker="*", ms=9.0, linestyle="none",
                color="black", label="refined headline protocol", zorder=5)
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
        _panel_label(ax, f"({chr(ord('a') + k)})")
    panels[2][0].legend(frameon=False, loc="upper left", fontsize=6.8)
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"fig2_horizon.{ext}", dpi=400 if ext == "png" else None)
    plt.close(fig)


def make_pmp_figure() -> None:
    _set_plot_style()
    fig = plt.figure(figsize=(7.15, 5.25))
    gs = fig.add_gridspec(2, 2, left=0.095, right=0.94, bottom=0.105, top=0.93,
                          wspace=0.28, hspace=0.30)
    gate_cmap = LinearSegmentedColormap.from_list("gate", ["#f3f3f3", "#263f6a"])
    cases = [
        ("Acceleration", Q_ACCEL, PROTO_ACCEL, YMIN_ACCEL, r"open when $G_e>0$"),
        ("Deceleration", Q_DELAY, PROTO_DELAY, YMIN_DELAY, r"open when $G_e<0$"),
    ]
    for col, (name, q0, proto, ymin, rule) in enumerate(cases):
        t, scores, controls = switching_scores(q0, proto, n=501)
        aperture = (controls - ymin) / (1.0 - ymin)
        ax_top = fig.add_subplot(gs[0, col])
        im = ax_top.imshow(aperture, aspect="auto", origin="lower", interpolation="nearest",
                           extent=[0, proto.horizon, 0.5, M + 0.5], vmin=0, vmax=1,
                           cmap=gate_cmap)
        ax_top.set_yticks(np.arange(1, M + 1), EDGE_LABELS)
        ax_top.set_xlabel(r"time $t$")
        ax_top.set_title(f"{name}: bang-bang gate state\n{rule}", pad=3)
        for sw in proto.switches:
            ax_top.axvline(sw, color="white", lw=0.65, alpha=0.9)
        if col == 0:
            ax_top.set_ylabel("edge")
            bounds = np.r_[0.0, np.cumsum(proto.durations)]
            x0, x1 = bounds[3], bounds[4]
            ax_top.add_patch(Rectangle((x0, 1.52), x1 - x0, 0.96, fill=False,
                                       ec="#d55e00", lw=1.5, zorder=6))
            ax_top.annotate("counter-gating", xy=((x0 + x1) / 2, 2.0),
                            xytext=(0.48, 0.13), textcoords="axes fraction",
                            ha="center", va="center", fontsize=6.9, color="#9b3f00",
                            arrowprops=dict(arrowstyle="->", color="#d55e00", lw=0.8))
        cax = fig.add_axes([ax_top.get_position().x1 + 0.007, ax_top.get_position().y0,
                            0.010, ax_top.get_position().height])
        cb = fig.colorbar(im, cax=cax, ticks=[0, 1])
        cb.ax.set_yticklabels(["high", "open"])
        cb.ax.tick_params(labelsize=6.5, length=2)
        _panel_label(ax_top, "(a)" if col == 0 else "(b)")

        ax_bot = fig.add_subplot(gs[1, col])
        scale = np.max(np.abs(scores), axis=1, keepdims=True)
        norm_scores = scores / np.maximum(scale, 1e-15)
        sim = ax_bot.imshow(norm_scores, aspect="auto", origin="lower", interpolation="bilinear",
                            extent=[0, proto.horizon, 0.5, M + 0.5], cmap="RdBu_r",
                            norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1))
        ax_bot.set_yticks(np.arange(1, M + 1), EDGE_LABELS)
        ax_bot.set_xlabel(r"time $t$")
        ax_bot.set_title(r"PMP score $G_e/\max_t|G_e|$", pad=3)
        if col == 0:
            ax_bot.set_ylabel("edge")
        for sw in proto.switches:
            ax_bot.axvline(sw, color="0.15", lw=0.55, alpha=0.7)
        cax2 = fig.add_axes([ax_bot.get_position().x1 + 0.007, ax_bot.get_position().y0,
                             0.010, ax_bot.get_position().height])
        cb2 = fig.colorbar(sim, cax=cax2, ticks=[-1, 0, 1])
        cb2.ax.tick_params(labelsize=6.5, length=2)
        _panel_label(ax_bot, "(c)" if col == 0 else "(d)")

    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"figS1_pmp.{ext}", dpi=400 if ext == "png" else None)
    plt.close(fig)


def make_modal_geometry_figure() -> None:
    """Show the local sacrifice and the modal reward behind festina lente relaxation."""
    _set_plot_style()
    acc = modal_geometry_data(Q_ACCEL, PROTO_ACCEL, YMIN_ACCEL,
                              Y_STATIC_ACCEL, maximize=False, n=1001)
    dec = modal_geometry_data(Q_DELAY, PROTO_DELAY, YMIN_DELAY,
                              Y_STATIC_DELAY, maximize=True, n=1001)
    fig = plt.figure(figsize=(7.15, 4.65))
    gs = fig.add_gridspec(2, 2, left=0.09, right=0.985, bottom=0.11, top=0.94,
                          wspace=0.28, hspace=0.36)
    colors = {"extreme": "#565656", "static": "#3b6fb6", "gate": "#c23b22"}

    ax = fig.add_subplot(gs[0, 0])
    ax.semilogy(acc["times"], np.maximum(acc["slow_extreme"], 1e-12),
                color=colors["extreme"], ls=(0, (4, 2)), label="all open")
    ax.semilogy(acc["times"], np.maximum(acc["slow_static"], 1e-12),
                color=colors["static"], ls=(0, (1.5, 1.5)), label="optimized static")
    ax.semilogy(acc["times"], np.maximum(acc["slow_gated"], 1e-12),
                color=colors["gate"], lw=1.9, label="timed gating")
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"slow-mode fraction $|\langle u_1|q\rangle|^2/\langle q|q\rangle$")
    ax.set_title("Acceleration: control evacuates the slow mode")
    ax.legend(frameon=False, loc="best", fontsize=6.7)
    _panel_label(ax, "(a)")

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(acc["times"], acc["rate_ratio"], color=colors["gate"], lw=1.6)
    ax.axhline(1.0, color="0.35", lw=0.8, ls="--")
    bounds = np.r_[0.0, np.cumsum(PROTO_ACCEL.durations)]
    ax.axvspan(bounds[3], bounds[4], color="#d55e00", alpha=0.09, lw=0)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"$\gamma_{\rm eff}[y(t)]/\gamma_{\rm eff}[y=1]$")
    ax.set_title("Every instant is no steeper than all-open")
    ax.text(0.96, 0.10, "local sacrifice", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.0, color="#9b3f00")
    _panel_label(ax, "(b)")

    ax = fig.add_subplot(gs[1, 0])
    ax.semilogy(dec["times"], np.maximum(dec["slow_extreme"], 1e-14),
                color=colors["extreme"], ls=(0, (4, 2)), label="all high")
    ax.semilogy(dec["times"], np.maximum(dec["slow_static"], 1e-14),
                color=colors["static"], ls=(0, (1.5, 1.5)), label="optimized static")
    ax.semilogy(dec["times"], np.maximum(dec["slow_gated"], 1e-14),
                color=colors["gate"], lw=1.9, label="timed gating")
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"slow-mode fraction $|\langle u_1|q\rangle|^2/\langle q|q\rangle$")
    ax.set_title("Deceleration: control injects the slow mode")
    ax.legend(frameon=False, loc="best", fontsize=6.7)
    _panel_label(ax, "(c)")

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(dec["times"], dec["rate_ratio"], color=colors["gate"], lw=1.6)
    ax.axhline(1.0, color="0.35", lw=0.8, ls="--")
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"$\gamma_{\rm eff}[y(t)]/\gamma_{\rm eff}[y=y_{\min}]$")
    ax.set_title("The dual protocol relaxes locally faster")
    ymax = max(1.1, min(8.0, 1.08 * float(np.max(dec["rate_ratio"]))))
    ax.set_ylim(0.92, ymax)
    ax.text(0.96, 0.88, "local sacrifice", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.0, color="#9b3f00")
    _panel_label(ax, "(d)")

    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"figS4_modal_geometry.{ext}",
                    dpi=400 if ext == "png" else None)
    plt.close(fig)


def make_robustness_figure(data: dict[str, np.ndarray]) -> None:
    _set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), constrained_layout=True)
    colors = {"acc": "#c23b22", "dec": "#3b6fb6"}
    ax = axes[0]
    x = 100.0 * data["eps_grid"]
    for key, label in [("acc", "acceleration"), ("dec", "deceleration")]:
        q = data[f"{key}_initial_quantiles"]
        ax.fill_between(x, q[:, 0], q[:, 2], color=colors[key], alpha=0.18, linewidth=0)
        ax.plot(x, q[:, 1], marker="o", ms=3.5, color=colors[key], label=label)
    ax.axhline(1, color="0.3", lw=0.8, ls="--")
    ax.set_xlabel(r"initial-state admixture $100\epsilon$ (\%)")
    ax.set_ylabel("gain over nominal static baseline")
    ax.set_yscale("log")
    ax.set_title("Initial-state perturbations")
    ax.legend(frameon=False)
    _panel_label(ax, "(a)")

    ax = axes[1]
    x = 100.0 * data["jitter_grid"]
    for key, label in [("acc", "acceleration"), ("dec", "deceleration")]:
        q = data[f"{key}_jitter_quantiles"]
        ax.fill_between(x, q[:, 0], q[:, 2], color=colors[key], alpha=0.18, linewidth=0)
        ax.plot(x, q[:, 1], marker="o", ms=3.5, color=colors[key], label=label)
    ax.axhline(1, color="0.3", lw=0.8, ls="--")
    ax.set_xlabel(r"log-normal timing jitter $100\sigma$ (\%)")
    ax.set_ylabel("gain over nominal static baseline")
    ax.set_yscale("log")
    ax.set_title("Switch-time perturbations")
    _panel_label(ax, "(b)")
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"figS2_robustness.{ext}", dpi=400 if ext == "png" else None)
    plt.close(fig)


def make_initial_ensemble_figure(simplex: dict[str, object]) -> None:
    """Show reoptimized acceleration gain across a specified simplex ensemble."""
    _set_plot_style()
    fig, ax = plt.subplots(figsize=(3.45, 2.85), constrained_layout=True)
    records = simplex["records"]
    w1 = np.array([r["slow_fraction"] for r in records], dtype=float)
    gain = np.array([r["gain_static"] for r in records], dtype=float)
    ax.scatter(w1, gain, s=20, facecolors="white", edgecolors="0.25", linewidths=0.65,
               label="uniform-Dirichlet states")
    nominal = simplex["nominal"]
    ax.scatter([nominal["slow_fraction"]], [nominal["gain_static_exact"]], marker="*",
               s=95, color="#c23b22", edgecolors="black", linewidths=0.45,
               label="headline state", zorder=5)
    ax.axhline(1.0, color="0.35", lw=0.75, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"initial slow-mode fraction $|c_1|^2/\chi^2(0)$")
    ax.set_ylabel("optimized timed/static gain")
    ax.set_title("Acceleration across the probability simplex")
    ax.legend(frameon=False, fontsize=6.7, loc="upper right")
    summary = simplex["summary"]
    ax.text(0.04, 0.05,
            rf"median $={summary['gain_quantiles_0_10_25_50_75_90_100'][3]:.2f}\times$"
            "\n" rf"${summary['count_gain_gt_7']}/{simplex['metadata']['samples']}>7\times$",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=7.0)
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"figS3_initial_ensemble.{ext}",
                    dpi=400 if ext == "png" else None)
    plt.close(fig)
