"""Plot Figure 1, following panels (a), (b), (c), and (d) in order.

Run from the project folder:
    code/.venv/bin/python code/run.py fig1

Input: data/fig1_kl_optimization.json (written by simulation/optimize_fig1_kl.py).

The numerical functions are shared with the simulation code. This file only
reads saved controls, calculates their curves, and sets the figure appearance.
"""

import json

import matplotlib
matplotlib.use("Agg")  # Save figures without opening a window.

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator

from common.paths import DATA, FIG
from model import fl_model as model
from model.fl_dynamics import sample_protocol, sample_static
from plotting.style import panel_label, set_plot_style, draw_network
from model.fl_kl_control import kl_value_gradient

# Change these values to change the line colors or output folder.
BASELINE_COLOR = "#555555"
STATIC_COLOR = "#2675B5"
TIMED_COLOR = "#C54129"
CLOSED_COLOR = "#f3f3f3"
OPEN_COLOR = "#263f6a"
HIGHLIGHT_COLOR = "#d55e00"
OUTPUT = FIG


def find_temporary_closures(protocol, ymin):
    """Find intervals where an edge is open, then closed, then open again."""
    boundaries = np.zeros(len(protocol.durations) + 1)
    boundaries[1:] = np.cumsum(protocol.durations)
    intervals = []
    number_of_stages = len(protocol.durations)
    threshold = (1 + ymin) / 2

    for edge in range(model.M):
        stage = 0
        while stage < number_of_stages:
            if protocol.stages[stage, edge] >= threshold:
                stage = stage + 1
                continue

            # We have reached the beginning of a closed interval.
            first_closed_stage = stage
            while stage < number_of_stages:
                if protocol.stages[stage, edge] >= threshold:
                    break
                stage = stage + 1

            # Exclude closures that start at t=0 or last until the final time.
            if first_closed_stage > 0 and stage < number_of_stages:
                start_time = float(boundaries[first_closed_stage])
                end_time = float(boundaries[stage])
                intervals.append((edge, start_time, end_time))

    return intervals


def plot_relaxation(ax, case, q0, protocol, is_delay):
    """Draw the three KL curves. Panels (b) and (d) use the same steps."""
    horizon = case["horizon"]
    static_controls = np.array(case["static"]["controls"])[0]

    if is_delay:
        baseline_controls = np.full(model.M, case["ymin"])
        baseline_name = "all high"
    else:
        baseline_controls = np.ones(model.M)
        baseline_name = "all open"

    # Calculate the state at 601 times for each of the three protocols.
    baseline_times, baseline_states = sample_static(q0, baseline_controls, horizon)
    static_times, static_states = sample_static(q0, static_controls, horizon)
    timed_times, timed_states = sample_protocol(q0, protocol)

    # Convert each state to KL. The shared function evaluates KL accurately
    # even near equilibrium; its second return value is not needed for plotting.
    baseline_kl = []
    for state in baseline_states:
        value, gradient = kl_value_gradient(state)
        baseline_kl.append(value)

    static_kl = []
    for state in static_states:
        value, gradient = kl_value_gradient(state)
        static_kl.append(value)

    timed_kl = []
    for state in timed_states:
        value, gradient = kl_value_gradient(state)
        timed_kl.append(value)

    # Plot each curve separately so its color and label are easy to change.
    ax.semilogy(baseline_times, baseline_kl, color=BASELINE_COLOR,
                lw=1.6, label=baseline_name)
    ax.semilogy(static_times, static_kl, color=STATIC_COLOR,
                lw=1.6, label="best-found static")
    ax.semilogy(timed_times, timed_kl, color=TIMED_COLOR,
                lw=1.6, label="timed gating")
    ax.legend(loc="lower left", frameon=True, facecolor="white",
              edgecolor="none", framealpha=1, fontsize=7.1, handlelength=2.1)

    # Add the two endpoint improvement factors in the upper-right corner.
    gain = case["gain_over_extreme"]
    if is_delay:
        gain_text = r"$%.3f\times10^3$" % (gain / 1000)
    else:
        gain_text = r"$%.2f\times$" % gain
    note = gain_text + " vs " + baseline_name + "\n"
    note = note + r"$%.2f\times$ vs static" % case["gain_over_static"]
    ax.text(0.98, 0.96, note, transform=ax.transAxes,
            ha="right", va="top", fontsize=7)

    if not is_delay:
        intervals = find_temporary_closures(protocol, case["ymin"])
        for edge, start_time, end_time in intervals:
            ax.axvspan(start_time, end_time, color=HIGHLIGHT_COLOR,
                       alpha=0.09, lw=0, zorder=-1)

    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"$D_{\rm KL}[p(t)\Vert\pi]$")
    ax.set_xlim(0, horizon * 1.025)
    ax.margins(y=0.12)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    # 1. Read the saved results. No optimization is performed here.
    data_file = DATA / "fig1_kl_optimization.json"
    with open(data_file, "r", encoding="utf-8") as file:
        results = json.load(file)

    acceleration = results["acceleration"]
    delay = results["delay"]
    acceleration_controls = np.array(acceleration["timed"]["controls"])
    acceleration_durations = np.array(acceleration["timed"]["durations"])
    delay_controls = np.array(delay["timed"]["controls"])
    delay_durations = np.array(delay["timed"]["durations"])

    # Protocol is the project's container for the control table and durations.
    acceleration_protocol = model.Protocol(acceleration_controls, acceleration_durations)
    delay_protocol = model.Protocol(delay_controls, delay_durations)

    # 2. Create the figure. These numbers preserve the original panel layout.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    set_plot_style()
    fig = plt.figure(figsize=(7.15, 5.55))
    grid = fig.add_gridspec(2, 2, left=0.075, right=0.985,
                           bottom=0.12, top=0.945, width_ratios=(1, 1.10),
                           wspace=0.32, hspace=0.40)

    # 3. Panel (a): six-state network. Keep the shared network drawing so the
    # node positions and edge symbols stay consistent with the other figures.
    ax_a = fig.add_subplot(grid[0, 0])
    draw_network(ax_a)
    panel_label(ax_a, "(a)")

    # 4. Panel (b): acceleration curves.
    ax_b = fig.add_subplot(grid[0, 1])
    plot_relaxation(ax_b, acceleration, model.Q_ACCEL, acceleration_protocol, False)
    ax_b.set_title("Accelerate")
    panel_label(ax_b, "(b)")

    # 5. Panel (c): gate schedule, using the exact stage boundaries.
    ax_c = fig.add_subplot(grid[1, 0])
    ymin = model.YMIN_ACCEL
    boundaries = np.zeros(len(acceleration_durations) + 1)
    boundaries[1:] = np.cumsum(acceleration_durations)
    gate_values = (acceleration_controls - ymin) / (1 - ymin)
    edge_boundaries = np.arange(model.M + 1) + 0.5
    gate_colors = LinearSegmentedColormap.from_list("kl_gates", [CLOSED_COLOR, OPEN_COLOR])
    ax_c.pcolormesh(boundaries, edge_boundaries, gate_values.T,
                    cmap=gate_colors, vmin=0, vmax=1, shading="flat", rasterized=False)

    for switch_time in boundaries[1:-1]:
        ax_c.axvline(switch_time, color="white", lw=0.5, alpha=0.8)

    intervals = find_temporary_closures(acceleration_protocol, ymin)
    for edge, start_time, end_time in intervals:
        box = Rectangle((start_time, edge + 0.52), end_time - start_time, 0.96,
                        fill=False, edgecolor=HIGHLIGHT_COLOR, lw=1.6)
        ax_c.add_patch(box)

    ax_c.set_yticks(np.arange(1, model.M + 1), model.EDGE_LABELS)
    ax_c.set_ylim(0.5, model.M + 0.5)
    ax_c.set_xlim(0, acceleration_protocol.horizon)
    ax_c.set_xlabel(r"time $t$")
    ax_c.set_ylabel("edge")
    ax_c.set_title("KL-optimized acceleration schedule")
    ax_c.xaxis.set_major_locator(MaxNLocator(nbins=5))
    panel_label(ax_c, "(c)")

    # 6. Panel (d): delay curves.
    ax_d = fig.add_subplot(grid[1, 1])
    plot_relaxation(ax_d, delay, model.Q_DELAY, delay_protocol, True)
    ax_d.set_title("Delay")
    panel_label(ax_d, "(d)")

    # 7. Add the schedule legend below the panels.
    open_symbol = Patch(facecolor=OPEN_COLOR, label="open")
    closed_symbol = Patch(facecolor=CLOSED_COLOR, edgecolor="0.65", label="high barrier")
    counter_gate_symbol = Patch(facecolor="none", edgecolor=HIGHLIGHT_COLOR,
                                label=r"$e_2$ counter-gate")
    fig.legend(handles=[open_symbol, closed_symbol, counter_gate_symbol],
               loc="lower center", bbox_to_anchor=(0.29, 0.015),
               ncol=3, frameon=False, fontsize=6.7, handlelength=1, columnspacing=1.0)

    # 8. Save both formats. PNG resolution and PDF settings match the original.
    fig.savefig(OUTPUT / "fig1_kl_optimized.pdf")
    fig.savefig(OUTPUT / "fig1_kl_optimized.png", dpi=400)
    plt.close(fig)
    print("Saved current Figure 1 to", OUTPUT)


if __name__ == "__main__":
    main()
