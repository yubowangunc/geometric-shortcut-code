# Festina lente relaxation: code and reproducibility package

This repository contains exact simulation and optimization code, publication
figures, and machine-readable numerical data for

> **Festina Lente Relaxation: The Fastest Route to Equilibrium Is Not the Steepest**

The paper defines *festina lente relaxation* as a finite-time gap between the
pointwise-steepest control and the terminal optimum: although the all-open
barrier landscape is the steepest admissible descent at every state, it need not
minimize the terminal distance to the common equilibrium. The optimal schedule
can instead use *counter-gating*, temporarily placing a barrier at the bound
opposite to the pointwise-steepest choice so as to reproject the residual among
relaxation modes.

## Contents

- `simulate.py`: compatibility entry point for reproducing endpoint checks,
  diagnostics, robustness simulations, data files, and all publication figures
  except the stage-ordering figure.
- `fl_model.py`, `fl_dynamics.py`, `fl_gradients.py`, `fl_analysis.py`,
  `fl_figures.py`, `fl_paths.py`: refactored implementation modules for,
  respectively, the six-state model, exact propagation, exact Frechet
  derivatives and optimization objectives, diagnostics/data generation,
  plotting, and shared paths.
- `reoptimize_studies.py`: checkpointed reoptimization of the target-time
  sweep, representative static anchor checks, and the acceleration
  initial-state ensemble.
- `pmp_shooting_refine.py`: local PMP shooting refinement of the headline
  bang-bang stage orders, solving the switching-time Hamiltonian-jump
  conditions with fixed stage order.
- `make_ordering_figure.py`: self-contained regeneration of the stage-ordering
  figure (main Fig. 2), which uses identical integrated apertures and varies
  only the stage order.
- `kl_optimization.py`: direct terminal-`D_KL` optimization for both tasks,
  with the exact relative-entropy gradient; writes `data/kl_optimization.json`.
- `minimal_three_state.py`: self-contained three-state (triangle) minimal
  realization; writes `data/minimal_three_state.json`.
- `figures/`: vector PDF and high-resolution PNG versions of all figures.
- `data/results.json`: headline endpoints, spectra, commutators, Loewner
  witness, exact-gradient check, KKT checks, counter-gating diagnostics, and
  PMP consistency statistics.
- `data/verified_protocols.npz`: model, protocols, trajectories, robustness
  arrays, time-resolved modal fractions, and local steepest-rate ratios.
- `data/static_reoptimization.json`: DIRECT plus 80-multistart reproduction of
  the two headline optimized-static baselines.
- `data/horizon_sweep.json`: independently reoptimized 20-slice target-time
  study.
- `data/horizon_static_anchor_checks.json`: DIRECT plus 30-multistart static
  checks at representative target times.
- `data/acceleration_simplex.json`: 40-state uniform-Dirichlet acceleration
  ensemble, with static and timed controls independently reoptimized for every
  state.
- `data/kl_optimization.json`: KL-optimal static and timed endpoints for both
  tasks, plus the relative-entropy gradient finite-difference error.
- `data/minimal_three_state.json`: three-state energies, conductances, initial
  state, two-stage protocol, and endpoint comparison.
- `data/pmp_shooting_refinement.json`: PMP shooting refinement results for the
  headline acceleration and deceleration stage orders.

The manuscript source, manuscript PDF, bibliography files, and editorial notes
are intentionally not tracked in this repository until public manuscript
release.

## Fast reproduction from the included optimized data

```bash
python simulate.py --samples 300
./build.sh
```

## Direct relative-entropy optimization and the minimal model

```bash
python kl_optimization.py       # KL-optimal static and timed controls, both tasks
python minimal_three_state.py   # three-state minimal realization
python pmp_shooting_refine.py   # local PMP switching-time refinement
```

`kl_optimization.py` reports, for acceleration, a KL-timed gain of `123x` over
all-open and `6.6x` over KL-optimized static control, and for delay `2.7e3x`
over all-high and `1.75x` over KL-optimized static; the relative-entropy
gradient passes a finite-difference check at `6.8e-7`. `minimal_three_state.py`
shows a complete-graph triangle beating all-open by `1.242x`.

## Fast reproduction from the included optimized data (continued)

This command sequence rebuilds the edge Laplacians, verifies all headline
endpoints, performs a random finite-difference check of the exact
divided-difference Frechet derivative, reruns the 300-sample local robustness
study, and regenerates every figure from the included long-study caches. If
local manuscript sources are present, `build.sh` also compiles the PDFs.

Python dependencies are NumPy, SciPy, and Matplotlib. LaTeX requires REVTeX
4.2 and standard AMS packages.

## Reoptimize the headline static baselines

```bash
python simulate.py --reoptimize-static --samples 300
```

This reruns DIRECT followed by 80 deterministic multistart L-BFGS-B
refinements for both headline static controls.

## Recompute the long studies

The following commands are substantially slower and write checkpoints after
every completed target time or initial state:

```bash
python reoptimize_studies.py horizon --task both --indices all
python reoptimize_studies.py anchors
python reoptimize_studies.py finalize-horizon

python reoptimize_studies.py ensemble --indices all
python reoptimize_studies.py finalize-ensemble

python simulate.py --samples 300
./build.sh
```

A convenience command runs all long optimizations sequentially:

```bash
python reoptimize_studies.py all
```

Individual zero-based indices can also be supplied:

```bash
python reoptimize_studies.py horizon --task acceleration --indices 8,9,10
python reoptimize_studies.py ensemble --indices 0,1,2,3
```

Existing checkpoints are skipped unless `--overwrite` is supplied.

## Verified headline values

- Acceleration (`y_min=0.05`, `T=2.2`): timed gating gives
  `chi2(T)=2.26880269e-4`, versus `2.95634993e-2` for all-open and
  `1.59895930e-3` for the optimized static landscape. The gains are `130.304`
  and `7.04759`, respectively.
- Along that timed acceleration trajectory, the instantaneous contraction rate
  is never larger than the all-open rate evaluated at the same state and falls
  to `0.310714` of it. Edge `e2` follows the nonmonotone sequence
  open -> high -> open.
- Deceleration (`y_min=0.30`, `T=4`): timed gating gives
  `chi2(T)=1.16433065e-3`, versus `4.35835360e-7` for all-high and
  `6.60616813e-4` for the optimized static landscape. The gains are `2671.49`
  and `1.76249`, respectively.
- The random exact-gradient check has maximum relative error `1.01e-8`.
- In the specified 40-state simplex ensemble, the median acceleration gain over
  independently optimized static control is `2.26`; 15 of 40 states exceed
  `7x`.
- The explicit static-ordering witness has largest eigenvalue
  `5.024707739e-3`, demonstrating that Loewner/eigenvalue ordering does not
  order finite-time terminal distances.

The manuscript deliberately uses “optimized” rather than “globally optimal”
for numerical baselines: the searches combine global heuristics and extensive
multistart refinement, but no interval certificate of global optimality is
claimed.
