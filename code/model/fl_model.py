"""Model constants, controls, and elementary coordinate transforms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

E = np.array(
    [
        0.8076297901178013,
        3.5377986947531740,
        2.7192458459383344,
        3.3969452944577383,
        2.5777450768220700,
        1.6261695907021458,
    ]
)
EDGES = np.array(
    [
        (0, 1),
        (1, 2),
        (1, 3),
        (3, 4),
        (2, 5),
        (0, 4),
        (3, 5),
        (4, 5),
    ],
    dtype=int,
)
EDGE_LABELS = [
    r"$e_1$",
    r"$e_2$",
    r"$e_3$",
    r"$e_4$",
    r"$e_5$",
    r"$e_6$",
    r"$e_7$",
    r"$e_8$",
]
PI = np.exp(-E)
PI /= PI.sum()
SQRT_PI = np.sqrt(PI)
N = len(E)
M = len(EDGES)


def build_edge_laplacians() -> tuple[np.ndarray, np.ndarray]:
    """Return maximal conductances and rank-one symmetrized edge Laplacians."""
    z = np.exp(-E).sum()
    gbar = np.empty(M)
    edge_laps = np.empty((M, N, N))
    for e, (i, j) in enumerate(EDGES):
        gbar[e] = np.exp(-0.5 * (E[i] + E[j])) / z
        v = np.zeros(N)
        v[i] = 1.0 / SQRT_PI[i]
        v[j] = -1.0 / SQRT_PI[j]
        edge_laps[e] = gbar[e] * np.outer(v, v)
    return gbar, edge_laps


GBAR, LE = build_edge_laplacians()


def laplacian(y: np.ndarray) -> np.ndarray:
    return np.tensordot(np.asarray(y, dtype=float), LE, axes=(0, 0))


def q_from_p(p: np.ndarray) -> np.ndarray:
    return (np.asarray(p, dtype=float) - PI) / SQRT_PI


def p_from_q(q: np.ndarray) -> np.ndarray:
    return PI + SQRT_PI * np.asarray(q, dtype=float)


def chi2(q: np.ndarray) -> float:
    return float(np.dot(q, q))


def kl_from_q(q: np.ndarray) -> float:
    p = np.clip(p_from_q(q), 1e-300, None)
    return float(np.sum(p * np.log(p / PI)))


@dataclass(frozen=True)
class Protocol:
    stages: np.ndarray
    durations: np.ndarray

    @property
    def horizon(self) -> float:
        return float(np.sum(self.durations))

    @property
    def switches(self) -> np.ndarray:
        return np.cumsum(self.durations)[:-1]


# Acceleration task.
P_ACCEL = np.array(
    [
        0.075907087131624917,
        0.00068632105258220014,
        0.17922383350469323,
        0.60420533496369422,
        0.031686832309436308,
        0.10829059103796922,
    ]
)
P_ACCEL /= P_ACCEL.sum()
Q_ACCEL = q_from_p(P_ACCEL)
YMIN_ACCEL = 0.05
T_ACCEL = 2.2
Y_STATIC_ACCEL = np.array([1.0, 1.0, 1.0, 1.0, 0.59280240672556717, 1.0, 0.05, 0.05])
PROTO_ACCEL = Protocol(
    stages=np.array(
        [
            [1.0, 1.0, 0.05, 1.0, 0.05, 1.0, 0.05, 0.05],
            [1.0, 1.0, 1.00, 1.0, 0.05, 1.0, 0.05, 0.05],
            [1.0, 1.0, 1.00, 1.0, 1.00, 1.0, 0.05, 0.05],
            [1.0, 0.05, 1.00, 1.0, 1.00, 1.0, 1.00, 0.05],
            [1.0, 1.0, 1.00, 1.0, 1.00, 1.0, 1.00, 1.00],
        ]
    ),
    durations=np.array([0.29100355, 0.76062900, 0.53517797, 0.28885264, 0.32433684]),
)

# Deceleration task. The initial residual is orthogonal to the slowest all-open mode.
P_DELAY = np.array(
    [
        0.49225674616363579,
        0.0036164502985596737,
        0.10038694056674771,
        0.0093868083862165309,
        0.20316337518287603,
        0.19118967940196419,
    ]
)
P_DELAY /= P_DELAY.sum()
Q_DELAY = q_from_p(P_DELAY)
YMIN_DELAY = 0.30
T_DELAY = 4.0
Y_STATIC_DELAY = np.array([0.3, 1.0, 0.3, 0.3, 0.3, 1.0, 1.0, 0.3])
PROTO_DELAY = Protocol(
    stages=np.array(
        [
            [0.3, 1.0, 1.0, 0.3, 0.3, 1.0, 1.0, 0.3],
            [0.3, 1.0, 0.3, 0.3, 0.3, 1.0, 1.0, 0.3],
            [0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3],
        ]
    ),
    durations=np.array([0.30159244, 0.77239761, 2.92600995]),
)
