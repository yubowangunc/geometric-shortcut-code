"""Draw the chi-squared reference protocols used in the supplemental studies."""

import matplotlib
import numpy as np
from common.paths import FIG

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator
from model.fl_dynamics import sample_protocol, sample_static
from plotting.style import panel_label, set_plot_style
from model.fl_model import (
    PROTO_ACCEL,
    PROTO_DELAY,
    Q_ACCEL,
    Q_DELAY,
    T_ACCEL,
    T_DELAY,
    Y_STATIC_ACCEL,
    Y_STATIC_DELAY,
    YMIN_ACCEL,
    YMIN_DELAY,
    M,
    kl_from_q,
)

COLORS = {"extreme": "#555555", "static": "#2675B5", "gate": "#C54129"}
METRIC_STYLES = {"kl": "-", "chi2": (0, (3.2, 1.8))}
MARKERS = {"extreme": None, "static": "s", "gate": "o"}


def metric_axes(fig, slot, title, panel_label, baseline_label, metric="kl"):
    """Create a single-metric panel with consistent protocol keys."""
    ax = fig.add_subplot(slot)
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[key],
            lw=1.6,
            ls=METRIC_STYLES[metric],
            marker=MARKERS[key],
            markersize=3.2,
            markerfacecolor="white",
            markeredgewidth=0.8,
            label=label,
        )
        for key, label in zip(
            ("extreme", "static", "gate"),
            (baseline_label, "best-found static", "timed gating"),
        )
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        frameon=True,
        framealpha=1,
        edgecolor="none",
        facecolor="white",
        fontsize=7.2,
        handlelength=2.1,
        handletextpad=0.6,
    )
    ax.set_title(title)
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"$D_{\rm KL}$" if metric == "kl" else r"$\chi^2$")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", which="major", length=3, pad=3)
    label_y = 1.12 if metric == "chi2" else 1.07
    ax.text(-0.14, label_y, panel_label, transform=ax.transAxes, fontsize=10, va="top")
    return ax


def curves(ax, q0, proto, y_ext, y_stat, horizon, metric):
    """Evaluate one divergence along the unchanged, predefined protocols."""
    t, q_gate = sample_protocol(q0, proto)
    _, q_ext = sample_static(q0, y_ext, horizon)
    _, q_stat = sample_static(q0, y_stat, horizon)
    for index, (key, qs) in enumerate(
        (("extreme", q_ext), ("static", q_stat), ("gate", q_gate))
    ):
        value = (
            np.array([kl_from_q(q) for q in qs])
            if metric == "kl"
            else np.einsum("ij,ij->i", qs, qs)
        )
        ax.semilogy(
            t,
            value,
            color=COLORS[key],
            ls=METRIC_STYLES[metric],
            lw=1.6,
            marker=MARKERS[key],
            markevery=(35 + 35 * index, 115),
            markersize=3.0,
            markerfacecolor="white",
            markeredgewidth=0.8,
        )
    ax.set_xlim(0, horizon * 1.025)
    ax.margins(y=0.12)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.yaxis.set_minor_locator(NullLocator())
    for switch in proto.switches:
        ax.axvline(switch, color="0.90", lw=0.45, zorder=0)
    return t, q_gate, q_ext, q_stat


def gain_note(ax, gain, static_gain, baseline_label, large=False):
    """Keep each metric's endpoint comparison in its own axes."""
    factor = r"%.2f\times10^3" % (gain / 1000) if large else r"%.0f\times" % gain
    ax.text(
        0.98,
        0.96,
        r"$%s$ vs %s" % (factor, baseline_label)
        + "\n"
        + r"$%.2f\times$ vs static" % static_gain,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
    )


def plot_acceleration(ax, metric="kl"):
    """Compare acceleration in relative entropy or chi-squared divergence."""
    t, qg, qo, qs = curves(
        ax,
        Q_ACCEL,
        PROTO_ACCEL,
        np.ones(M),
        Y_STATIC_ACCEL,
        T_ACCEL,
        metric,
    )
    sw = np.r_[0.0, np.cumsum(PROTO_ACCEL.durations)]
    ax.axvspan(sw[3], sw[4], color="#d55e00", alpha=0.09, lw=0, zorder=-1)
    g_chi = (qo[-1] @ qo[-1]) / (qg[-1] @ qg[-1])
    g_chi_s = (qs[-1] @ qs[-1]) / (qg[-1] @ qg[-1])
    g_kl = kl_from_q(qo[-1]) / kl_from_q(qg[-1])
    g_kl_s = kl_from_q(qs[-1]) / kl_from_q(qg[-1])
    gain, static_gain = (g_kl, g_kl_s) if metric == "kl" else (g_chi, g_chi_s)
    gain_note(ax, gain, static_gain, "all open")
    return g_chi, g_chi_s, g_kl, g_kl_s


def plot_delay(ax, metric="kl"):
    """Compare delay in relative entropy or chi-squared divergence."""
    t, qg, qh, qs = curves(
        ax,
        Q_DELAY,
        PROTO_DELAY,
        np.full(M, YMIN_DELAY),
        Y_STATIC_DELAY,
        T_DELAY,
        metric,
    )
    r_chi = (qg[-1] @ qg[-1]) / (qh[-1] @ qh[-1])
    r_chi_s = (qg[-1] @ qg[-1]) / (qs[-1] @ qs[-1])
    r_kl = kl_from_q(qg[-1]) / kl_from_q(qh[-1])
    r_kl_s = kl_from_q(qg[-1]) / kl_from_q(qs[-1])
    gain, static_gain = (r_kl, r_kl_s) if metric == "kl" else (r_chi, r_chi_s)
    gain_note(ax, gain, static_gain, "all high", large=True)
    return r_chi, r_chi_s, r_kl, r_kl_s


def save_figure(fig, output_stem):
    """Write vector and raster versions of a completed figure."""
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{output_stem}.{ext}", dpi=400 if ext == "png" else None)
    plt.close(fig)


def make_chi2_supplement(output_stem):
    """Show acceleration and delay for the chi-squared reference controls."""
    fig = plt.figure(figsize=(7.15, 2.85))
    grid = fig.add_gridspec(
        1,
        2,
        left=0.075,
        right=0.985,
        bottom=0.18,
        top=0.89,
        wspace=0.28,
    )
    acceleration_axis = metric_axes(
        fig, grid[0, 0], "Acceleration", "(a)", "all open", metric="chi2"
    )
    plot_acceleration(acceleration_axis, metric="chi2")
    delay_axis = metric_axes(fig, grid[0, 1], "Delay", "(b)", "all high", metric="chi2")
    plot_delay(delay_axis, metric="chi2")
    save_figure(fig, output_stem)


def main():
    """Generate the current chi-squared supplemental figure."""
    FIG.mkdir(parents=True, exist_ok=True)
    set_plot_style()
    make_chi2_supplement("figS_fig1_chi2")
    print("Saved Figure S1 to", FIG)


if __name__ == "__main__":
    main()
