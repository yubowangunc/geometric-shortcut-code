# Slow is fast: raising barriers to accelerate thermal relaxation

Code, data, and figures for the Letter by Yubo Wang and Zhiyue Lu and its
Supplemental Material (SM).

```text
code/      programs (Python)
code/data/ saved numerical results
figures/   the figures as used in the Letter and the SM
```

## Which program makes which figure

All paths are inside `code/`. Each figure script only reads saved data and draws;
the "computed by" column lists the program that produced the data.

| Figure | Drawn by | Data in `data/` | Computed by |
|---|---|---|---|
| Fig. 1: six-state network, KL-optimized acceleration and delay | `plotting/make_fig1.py` | `fig1_kl_optimization.json` | `simulation/optimize_fig1_kl.py` |
| Fig. 2(a): arrival-time savings in network ensembles | `plotting/make_fig2.py` | `fig2_topology_sweep.json`, `fig2_random_graphs.json` | `simulation/sweep_topology.py`, `simulation/random_graphs.py` |
| Fig. 2(b): slowest-mode reduction $r_c$ against total reduction $r_\chi$ of the terminal chi-square | `plotting/make_fig2.py` | `fig2_terminal_modes.json` | `analysis/fig2_analysis.py` (run by `make_fig2.py`) |
| Fig. S1: chi-square trajectories of the reference protocols | `plotting/make_fig_s1.py` | none (protocols in `model/fl_model.py`) | n/a |
| Fig. S2: slow-mode fraction and same-state rate ratio | `plotting/make_fig_s2.py` | none (protocols in `model/fl_model.py`) | n/a |
| Fig. S3: KL-optimized protocols and switching scores | `plotting/make_fig_s3.py` | `fig1_kl_optimization.json` | `simulation/optimize_fig1_kl.py` |
| Fig. S4: gains across final times | `plotting/make_fig_s4.py` | `figS4_horizon_sweep.json` | `simulation/sweep_horizon.py` |
| Fig. S5: randomized initial probabilities and state energies | `plotting/make_fig_s5.py` | `figS5_robustness.json` | `simulation/sweep_robustness.py` |

Output file names in `figures/`: `fig1_kl_optimized`, `fig2_generality`,
`figS_fig1_chi2` (S1), `figS_modal_geometry` (S2), `figS_pmp` (S3), `figS_horizon` (S4),
`figS_robustness` (S5).

Numbers and tables in the SM:

| SM content | Program |
|---|---|
| Table S3 (chi-square reference protocols), six-state model and initial states | `model/fl_model.py` |
| Table S4 (gains of both protocol pairs), arrival times, slow-mode elimination | `analysis/six_state_numbers.py` → `data/si_six_state_numbers.json` |
| Table S5 (KL-optimized protocols) | `data/fig1_kl_optimization.json` |
| Table S6 (gains across final times) | `data/figS4_horizon_sweep.json` |
| Table S7 (network ensembles), statistics of Fig. 2(b) | `analysis/network_table.py` |
| Slowest mode of the bottleneck networks | `analysis/bottleneck_modes.py` |
| Minimal three-state example (the 51-fold reduction quoted in the Letter) | `analysis/three_state_example.py` |
| Commutator and slow-mode-elimination checks | `analysis/derivation_checks.py` |
| Check of the sweep optimizer on the six-state example | `analysis/validate_optimizer.py` |

The KL-optimized protocols are the ones shown in Fig. 1 of the Letter. The
"chi-square reference protocols" are the same six-state problem optimized for
terminal chi-square; the SM uses them in Figs. S1 and S2 and in the arrival-time
section, and compares the two in Table S4.

## Shared modules

- `model/`: the six-state model (`fl_model.py`), exact propagation (`fl_dynamics.py`),
  exact gradients (`fl_gradients.py`, `fl_kl_control.py`), and diagnostics along a
  protocol (`fl_analysis.py`).
- `common/`: paths, JSON input/output, and the batched optimizer used by all
  network sweeps (`sweep_lib.py`).
- `plotting/style.py`: figure style and the network drawing of Fig. 1(a).

## Running

```bash
bash code/setup_env.sh            # create code/.venv and install the dependencies
bash code/run_all.sh figures      # redraw all figures from the saved data
```

Single tasks, from the `code/` directory (`python run.py --help` lists them):

```bash
.venv/bin/python run.py fig-s3        # one figure
.venv/bin/python run.py numbers       # six-state numbers of the SM
.venv/bin/python run.py network-table # SM Table S7
.venv/bin/python run.py three-state   # three-state example of the SM (about one minute)
.venv/bin/python run.py optimize-kl   # redo the Fig. 1 optimization
.venv/bin/python run.py horizon       # redo the Fig. S4 sweep (about one minute)
.venv/bin/python run.py test          # regression tests
```

`bash code/run_all.sh quick` runs reduced sweeps as a workflow check and writes
`*_quick.json` files; `bash code/run_all.sh full` reruns the horizon, network, and
robustness sweeps (the topology sweep takes about 35 minutes on one core).

Tested with Python 3.14.2. Direct dependencies are in
`code/environment/requirements.txt`; exact versions are in
`code/environment/requirements-lock.txt`.

## Notes

- In Fig. 2(b) and in `data/fig2_terminal_modes.json`, `slow_mode_reduction` is
  $r_c$, `total_reduction` is $r_\chi$, and `other_mode_reduction` is $r_{\rm rest}$
  of the SM, with $r_\chi=r_c+r_{\rm rest}$. The best-found timed protocol is called
  "timed" in the code and data and "optimized" in Fig. 2(b).
- The legends say "all high" for the protocol with every barrier at its maximum
  height ($y_e=y_e^{\min}$), called all-high in the Letter.
- `figures/figS_modal_geometry.pdf` was drawn with an earlier font setup. The
  current script reproduces the same curves; text rendering can differ slightly.
