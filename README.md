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
| Fig. 2(b): slowest-mode share of the error reduction | `plotting/make_fig2.py` | `fig2_terminal_modes.json` | `analysis/fig2_analysis.py` (run by `make_fig2.py`) |
| Fig. S1: chi-square trajectories of the reference protocols | `plotting/make_fig_s1.py` | none (protocols in `model/fl_model.py`) | n/a |
| Fig. S2: slow-mode fraction and same-state rate ratio | `plotting/make_fig_s2.py` | none (protocols in `model/fl_model.py`) | n/a |
| Fig. S3: KL-optimized protocols and switching scores | `plotting/make_fig_s3.py` | `fig1_kl_optimization.json` | `simulation/optimize_fig1_kl.py` |
| Fig. S4: gains across final times | `plotting/make_fig_s4.py` | `figS4_horizon_sweep.json` | see "Limits" below |
| Fig. S5: randomized initial probabilities and state energies | `plotting/make_fig_s5.py` | `figS5_robustness.json` | `simulation/sweep_robustness.py` |

Output file names in `figures/`: `fig1_kl_optimized`, `fig2_generality_v3_no_boxes`,
`figS_fig1_chi2` (S1), `figS_modal_geometry` (S2), `figS_pmp` (S3), `figS_horizon` (S4),
`figS_robustness` (S5).

Numbers and tables in the SM:

| SM content | Program |
|---|---|
| Table S3 (chi-square reference protocols), six-state model and initial states | `model/fl_model.py` |
| Table S4 (gains of both protocol pairs), arrival times, slow-mode elimination | `analysis/six_state_numbers.py` → `data/si_six_state_numbers.json` |
| Table S5 (KL-optimized protocols) | `data/fig1_kl_optimization.json` |
| Table S7 (network ensembles), Spearman correlations | `analysis/network_table.py` |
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
.venv/bin/python run.py optimize-kl   # redo the Fig. 1 optimization
.venv/bin/python run.py test          # regression tests
```

`bash code/run_all.sh quick` runs reduced sweeps as a workflow check and writes
`*_quick.json` files; `bash code/run_all.sh full` reruns the network and
robustness sweeps (the topology sweep takes about 35 minutes on one core).

Tested with Python 3.14.2. Direct dependencies are in
`code/environment/requirements.txt`; exact versions are in
`code/environment/requirements-lock.txt`.

## Limits

- Fig. S4 is drawn from the saved sweep `data/figS4_horizon_sweep.json`. The
  program that produced it, `reoptimize_studies.py`, belongs to the first
  version of this repository and is available in its git history; it has not
  been ported to the current layout.
- `figures/figS_modal_geometry.pdf` and `figures/fig2_generality_v3_no_boxes.pdf`
  were drawn with an earlier font setup. The current scripts reproduce the same
  curves and points; text rendering can differ slightly.
