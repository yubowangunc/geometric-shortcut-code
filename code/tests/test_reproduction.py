"""Small numerical regression checks; no new sweeps or output files."""

import importlib
import unittest
from unittest.mock import patch

import numpy as np
from common.paths import DATA
from common.io_utils import read_json
from model import fl_model as model
from model.fl_dynamics import evolve_protocol, propagator
from model.fl_gradients import gradient_check


class ReproductionTests(unittest.TestCase):
    def test_entry_modules_do_not_run_on_import(self):
        modules = [
            "plotting.make_fig1",
            "plotting.make_fig2",
            "plotting.make_fig_s1",
            "plotting.make_fig_s2",
            "plotting.make_fig_s3",
            "plotting.make_fig_s4",
            "plotting.make_fig_s5",
            "simulation.optimize_fig1_kl",
            "simulation.sweep_topology",
            "simulation.random_graphs",
            "simulation.sweep_horizon",
            "simulation.sweep_robustness",
            "analysis.fig2_analysis",
            "analysis.six_state_numbers",
            "analysis.network_table",
            "analysis.bottleneck_modes",
            "analysis.three_state_example",
            "analysis.derivation_checks",
            "analysis.validate_optimizer",
        ]
        with patch("common.io_utils.write_json") as write, patch(
            "matplotlib.pyplot.figure"
        ) as figure:
            for name in modules:
                importlib.reload(importlib.import_module(name))
            write.assert_not_called()
            figure.assert_not_called()

    def test_six_state_endpoints_match_shipped_numbers(self):
        reference = read_json(DATA / "si_six_state_numbers.json")["six_state"]["chi2_T"]
        states = {
            "open": propagator(np.ones(model.M), model.T_ACCEL) @ model.Q_ACCEL,
            "static": propagator(model.Y_STATIC_ACCEL, model.T_ACCEL) @ model.Q_ACCEL,
            "timed": evolve_protocol(model.Q_ACCEL, model.PROTO_ACCEL),
        }
        for name, residual in states.items():
            with self.subTest(protocol=name):
                np.testing.assert_allclose(
                    residual @ residual, reference[name], rtol=1e-8, atol=1e-12
                )

    def test_exact_gradient_matches_finite_difference(self):
        result = gradient_check()
        self.assertLess(result["max_absolute_error"], 1e-6)

    def test_robustness_sweeps_preserve_the_matched_inputs(self):
        from simulation.sweep_robustness import sample_conditions

        conditions = sample_conditions(20, seed=20261201)
        initial, energies = conditions["initial_probabilities"], conditions["state_energies"]
        for group in initial:
            np.testing.assert_allclose(group["p0"].sum(axis=1), 1)
            np.testing.assert_array_equal(group["energies"], np.tile(model.E, (20, 1)))
        for group in energies:
            np.testing.assert_array_equal(group["p0"], initial[1]["p0"])
            np.testing.assert_allclose(group["energies"] / group["sigma_E"], energies[1]["energies"])

    def test_terminal_mode_decomposition_matches_forward_propagation(self):
        from analysis.fig2_analysis import terminal_mode_data

        q_open = propagator(np.ones(model.M), model.T_ACCEL) @ model.Q_ACCEL
        q_timed = evolve_protocol(model.Q_ACCEL, model.PROTO_ACCEL)
        _, basis = np.linalg.eigh(model.laplacian(np.ones(model.M)))
        open_modes = (basis.T @ q_open) ** 2
        timed_modes = (basis.T @ q_timed) ** 2
        chi_open = q_open @ q_open
        chi_timed = q_timed @ q_timed
        record = {
            "graph": 0, "N": model.N, "gain": chi_open / chi_timed,
            "chi_open": chi_open, "chi_timed": chi_timed,
            "slow_open_sq": open_modes[1], "slow_timed_sq": timed_modes[1],
        }
        result = terminal_mode_data({"B": 1, "results": [record]})["results"][0]
        expected_rest = (open_modes[2:].sum() - timed_modes[2:].sum()) / chi_open
        self.assertAlmostEqual(result["other_mode_reduction"], expected_rest, places=12)
        self.assertAlmostEqual(
            result["slow_mode_reduction"] + result["other_mode_reduction"],
            (chi_open - chi_timed) / chi_open, places=12,
        )

    def test_three_state_single_switch_gain(self):
        from scipy.optimize import minimize_scalar

        from analysis import three_state_example as chain

        best = minimize_scalar(lambda tau: chain.chi2(chain.single_switch(tau)),
                               bounds=(0.0, chain.T), method="bounded", options={"xatol": 1e-12})
        gain = chain.chi2(chain.step(chain.Q0, np.ones(2), chain.T)) / best.fun
        self.assertAlmostEqual(best.x * chain.GAMMA_1, 0.2036, places=3)
        self.assertAlmostEqual(gain, 50.8, places=1)


if __name__ == "__main__":
    unittest.main()
