"""Six-state numbers quoted in the Supplemental Material, recomputed from the model.

Covers the chi-square reference protocols of SI Table S3 (endpoints, static landscape,
slow-mode amplitudes, same-state rate ratio, arrival times, slow-mode elimination) and
the comparison with the KL-optimized protocols of Fig. 1 (SI Table S4).

Conventions:
  * chi^2 thresholds eps are absolute values of chi^2[p(t)||pi].
  * gamma_1 is the all-open slow rate; arrival-time savings are in units of 1/gamma_1.
Writes data/si_six_state_numbers.json and prints it.
"""

import json

import numpy as np
from common.paths import DATA
from common.io_utils import read_json, write_json
from model import fl_model as fm
from scipy.linalg import expm


def compute_six_state_numbers():
    """Compute six-state endpoints, criteria, arrival times, and control diagnostics."""

    def chi2(q):
        return float(q @ q)

    def kl(q):
        return fm.kl_from_q(q)

    def Lof(y):
        return fm.laplacian(np.asarray(y, float))

    # ----------------------------------------------------------------------------------------------
    # six-state acceleration task
    # ----------------------------------------------------------------------------------------------
    q0 = fm.Q_ACCEL
    T = fm.T_ACCEL
    ymin = fm.YMIN_ACCEL
    proto = fm.PROTO_ACCEL
    L_open = Lof(np.ones(fm.M))
    L_stat = Lof(fm.Y_STATIC_ACCEL)
    w_o, V_o = np.linalg.eigh(L_open)
    w_s, V_s = np.linalg.eigh(L_stat)
    g1, g2 = w_o[1], w_o[2]
    c_o = V_o.T @ q0
    c_s = V_s.T @ q0

    def run_stages(stages, durations, q, t_end=None):
        """propagate through piecewise-constant stages; returns final q (and optionally truncates at t_end)."""
        t = 0.0
        for y, d in zip(stages, durations):
            if t_end is not None and t + d > t_end:
                return expm(-Lof(y) * (t_end - t)) @ q
            q = expm(-Lof(y) * d) @ q
            t += d
        return q

    qT_timed = run_stages(proto.stages, proto.durations, q0)
    six = dict(
        T=T,
        ymin=ymin,
        gamma_open=w_o.tolist(),
        gamma_static=w_s.tolist(),
        gamma1=float(g1),
        gamma2=float(g2),
        T_in_slow_times=float(T * g1),
        c2_open=(c_o**2).tolist(),
        c2_static=(c_s**2).tolist(),
        chi2_0=chi2(q0),
        slow_weight_open=float(c_o[1] ** 2 / chi2(q0)),
        slow_weight_static=float(c_s[1] ** 2 / chi2(q0)),
        gamma1_ratio_static_over_open=float(w_s[1] / g1),
    )
    chi_open_T = float(np.sum(c_o**2 * np.exp(-2 * w_o * T)))
    chi_stat_T = float(np.sum(c_s**2 * np.exp(-2 * w_s * T)))
    chi_timed_T = chi2(qT_timed)
    six["chi2_T"] = dict(
        open=chi_open_T,
        static=chi_stat_T,
        timed=chi_timed_T,
        gain_timed_over_open=chi_open_T / chi_timed_T,
        gain_timed_over_static=chi_stat_T / chi_timed_T,
        gain_static_over_open=chi_open_T / chi_stat_T,
    )
    # relative entropy along the same (chi2-optimal) protocols
    q_open_T = V_o @ (c_o * np.exp(-w_o * T))
    q_stat_T = V_s @ (c_s * np.exp(-w_s * T))
    six["KL_T_chi2protocols"] = dict(
        open=kl(q_open_T),
        static=kl(q_stat_T),
        timed=kl(qT_timed),
        gain_timed_over_open=kl(q_open_T) / kl(qT_timed),
        gain_timed_over_static=kl(q_stat_T) / kl(qT_timed),
    )
    # delay task endpoints (chi2)
    qd0 = fm.Q_DELAY
    Td = fm.T_DELAY
    L_high = Lof(np.full(fm.M, fm.YMIN_DELAY))
    L_sd = Lof(fm.Y_STATIC_DELAY)
    qd_high = expm(-L_high * Td) @ qd0
    qd_stat = expm(-L_sd * Td) @ qd0
    qd_timed = run_stages(fm.PROTO_DELAY.stages, fm.PROTO_DELAY.durations, qd0)
    six["delay"] = dict(
        T=Td,
        ymin=fm.YMIN_DELAY,
        chi2_high=chi2(qd_high),
        chi2_static=chi2(qd_stat),
        chi2_timed=chi2(qd_timed),
        ratio_timed_over_high=chi2(qd_timed) / chi2(qd_high),
        ratio_timed_over_static=chi2(qd_timed) / chi2(qd_stat),
        KL_high=kl(qd_high),
        KL_static=kl(qd_stat),
        KL_timed=kl(qd_timed),
        KLratio_timed_over_high=kl(qd_timed) / kl(qd_high),
        KLratio_timed_over_static=kl(qd_timed) / kl(qd_stat),
    )

    # --- contraction-rate ratio along the protocol, slow-mode amplitude at switches
    ts = np.linspace(0, T, 2201)
    ratio = []
    c1_prot = []
    chi_prot = []
    for t in ts:
        q = run_stages(proto.stages, proto.durations, q0, t_end=t)
        # current stage
        tt = 0.0
        y = proto.stages[-1]
        for yk, d in zip(proto.stages, proto.durations):
            if t < tt + d:
                y = yk
                break
            tt += d
        n = q / np.linalg.norm(q)
        ratio.append((n @ Lof(y) @ n) / (n @ L_open @ n))
        c1_prot.append(V_o[:, 1] @ q)
        chi_prot.append(q @ q)
    ratio = np.array(ratio)
    c1_prot = np.array(c1_prot)
    chi_prot = np.array(chi_prot)
    sw = np.cumsum(proto.durations)[:-1]
    c1_open_t = c_o[1] * np.exp(-g1 * ts)
    six["rate_ratio_min"] = float(ratio.min())
    six["rate_ratio_max"] = float(ratio.max())
    six["c1"] = dict(
        c1_0=float(c_o[1]),
        c1_T=float(c1_prot[-1]),
        evacuation_factor=float(abs(c_o[1] / c1_prot[-1])),
        crosses_zero=bool(np.any(np.sign(c1_prot[1:]) != np.sign(c1_prot[0]))),
        ratio_to_open_at_switches=[
            float(
                abs(c1_prot[np.searchsorted(ts, s)] / c1_open_t[np.searchsorted(ts, s)])
            )
            for s in sw
        ],
        switch_times=sw.tolist(),
    )
    six["Delta_t_inf_timed"] = float(
        (np.log(abs(c_o[1] / c1_prot[-1])) - g1 * T)
    )  # in units of 1/gamma1
    six["final_modal_amplitudes_timed"] = np.abs(V_o.T @ qT_timed).tolist()

    # --- arrival times vs eps (absolute chi2): open, static, timed(+open), annihilation {5,7,8}(+open)
    def arrival_static(L, q, eps, tmax=600.0):
        w, V = np.linalg.eigh(L)
        c = V.T @ q
        f = lambda t: np.sum(c**2 * np.exp(-2 * w * t)) - eps
        if f(0.0) <= 0:
            return 0.0
        lo, hi = 0.0, tmax
        assert f(hi) < 0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if f(mid) > 0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def arrival_piecewise(stages, durations, q, eps):
        """earliest time chi2 <= eps along piecewise-constant stages followed by all-open."""
        t = 0.0
        for y, d in zip(stages, durations):
            L = Lof(y)
            w, V = np.linalg.eigh(L)
            c = V.T @ q
            f = lambda s: np.sum(c**2 * np.exp(-2 * w * s)) - eps
            if f(d) <= 0:
                lo, hi = 0.0, d
                for _ in range(200):
                    mid = 0.5 * (lo + hi)
                    if f(mid) > 0:
                        lo = mid
                    else:
                        hi = mid
                return t + 0.5 * (lo + hi)
            q = expm(-L * d) @ q
            t += d
        return t + arrival_static(L_open, q, eps)

    # annihilation protocol: close {5,7,8} until c1 = 0 (bisection), then all-open
    y_ann = np.ones(fm.M)
    y_ann[[4, 6, 7]] = ymin
    L_ann = Lof(y_ann)
    wa, Va = np.linalg.eigh(L_ann)
    ca = Va.T @ q0
    f_c1 = lambda t: V_o[:, 1] @ (Va @ (ca * np.exp(-wa * t)))
    tt = np.linspace(0, 6 / g1, 60001)
    vals = np.array([f_c1(t) for t in tt])
    k = np.argmax(np.sign(vals) != np.sign(vals[0]))
    assert k > 0, "no zero crossing found"
    lo, hi = tt[k - 1], tt[k]
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if np.sign(f_c1(mid)) == np.sign(vals[0]):
            lo = mid
        else:
            hi = mid
    tau_ann = 0.5 * (lo + hi)
    q_ann = Va @ (ca * np.exp(-wa * tau_ann))
    six["annihilation"] = dict(
        closed_edges_1based=[5, 7, 8],
        tau_star=float(tau_ann),
        tau_star_g1=float(tau_ann * g1),
        q_norm_ratio=float(np.linalg.norm(q_ann) / np.linalg.norm(q0)),
        c1_residual=float(V_o[:, 1] @ q_ann),
        slope_per_efold=float(0.5 * (1 - g1 / g2)),
    )
    rows = []
    for eps in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14]:
        to = arrival_static(L_open, q0, eps)
        tst = arrival_static(L_stat, q0, eps)
        tti = arrival_piecewise(proto.stages, proto.durations, q0, eps)
        tan = arrival_piecewise([y_ann], [tau_ann], q0, eps)
        rows.append(
            dict(
                eps=eps,
                t_open=to * g1,
                t_static=tst * g1,
                t_timed=tti * g1,
                t_annihilation=tan * g1,
                save_static=(to - tst) * g1,
                save_timed=(to - tti) * g1,
                save_annihilation=(to - tan) * g1,
            )
        )
    six["arrival_table"] = rows
    # epsilon where all-open overtakes the static landscape
    dfun = lambda le: arrival_static(L_open, q0, 10**le) - arrival_static(
        L_stat, q0, 10**le
    )
    lo, hi = -2.0, -30.0
    assert dfun(lo) > 0 and dfun(hi) < 0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if dfun(mid) > 0:
            lo = mid
        else:
            hi = mid
    eps_x = 10 ** (0.5 * (lo + hi))
    six["static_crossing"] = dict(
        eps_chi2=float(eps_x),
        eps_relative=float(eps_x / chi2(q0)),
        t_cross_g1=float(arrival_static(L_open, q0, eps_x) * g1),
        static_loss_slope_per_efold=float(0.5 * (1 / g1 - 1 / w_s[1]) * g1),
    )
    # crossing between displayed timed protocol and annihilation protocol
    dfun2 = lambda le: arrival_piecewise(
        proto.stages, proto.durations, q0, 10**le
    ) - arrival_piecewise([y_ann], [tau_ann], q0, 10**le)
    grid = np.linspace(-2, -14, 121)
    vals2 = np.array([dfun2(x) for x in grid])
    kx = np.argmax(vals2 > 0) if np.any(vals2 > 0) else None
    six["timed_vs_annihilation_crossing_eps"] = float(10 ** grid[kx]) if kx else None
    return six


def compare_with_kl_protocols():
    """Terminal gains of the KL-optimized and chi-square reference protocols (SI Table S4)."""
    saved = read_json(DATA / "fig1_kl_optimization.json")
    table = {}
    tasks = [
        ("acceleration", fm.Q_ACCEL, fm.T_ACCEL, np.ones(fm.M), fm.PROTO_ACCEL, fm.Y_STATIC_ACCEL),
        ("delay", fm.Q_DELAY, fm.T_DELAY, np.full(fm.M, fm.YMIN_DELAY), fm.PROTO_DELAY, fm.Y_STATIC_DELAY),
    ]

    def end(q, stages, durations):
        for y, d in zip(stages, durations):
            q = expm(-fm.laplacian(np.asarray(y, float)) * d) @ q
        return q

    for task, q0, T, y_extreme, reference, reference_static in tasks:
        case = saved[task]
        extreme = end(q0, [y_extreme], [T])
        pairs = {
            "kl_optimized": (end(q0, case["static"]["controls"], [T]),
                             end(q0, case["timed"]["controls"], case["timed"]["durations"])),
            "chi2_reference": (end(q0, [reference_static], [T]),
                               end(q0, reference.stages, reference.durations)),
        }
        table[task] = {}
        for name, (static, timed) in pairs.items():
            row = {}
            for metric, f in (("kl", fm.kl_from_q), ("chi2", lambda q: float(q @ q))):
                if task == "acceleration":
                    row[f"{metric}_gain_vs_extreme"] = f(extreme) / f(timed)
                    row[f"{metric}_gain_vs_static"] = f(static) / f(timed)
                else:
                    row[f"{metric}_gain_vs_extreme"] = f(timed) / f(extreme)
                    row[f"{metric}_gain_vs_static"] = f(timed) / f(static)
            table[task][name] = row
    return table


def main():
    out = {"six_state": compute_six_state_numbers(), "protocol_comparison": compare_with_kl_protocols()}
    write_json(DATA / "si_six_state_numbers.json", out, indent=1, default=float)
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
