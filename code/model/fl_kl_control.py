"""Terminal relative entropy and exact derivatives for six-state controls."""

import numpy as np

from .fl_model import LE, PI, SQRT_PI


def kl_value_gradient(q):
    """Evaluate KL stably on the conserved-probability subspace.

    Subtracting the conserved linear term avoids cancellation near equilibrium.
    Its gradient differs from the unrestricted KL gradient only by sqrt(pi),
    which is annihilated by every edge generator.
    """
    ratio = np.asarray(q, dtype=float) / SQRT_PI
    if np.any(ratio <= -1):
        raise ValueError("KL requires strictly positive probabilities.")
    terms = (1 + ratio) * np.log1p(ratio) - ratio
    small = np.abs(ratio) < 1e-3
    r = ratio[small]
    terms[small] = r**2 * (0.5 + r * (-1 / 6 + r * (1 / 12 + r * (-1 / 20 + r / 30))))
    return float(PI @ terms), SQRT_PI * np.log1p(ratio)


def value_gradients(q0, controls, durations):
    """Return terminal KL, control derivatives, duration derivatives, and q(T)."""
    controls = np.asarray(controls, dtype=float)
    durations = np.asarray(durations, dtype=float)
    stages = len(durations)
    laps = np.einsum("ke,eij->kij", controls, LE)
    eigenvalues, vectors = np.linalg.eigh(laps)
    transpose = vectors.swapaxes(-1, -2)
    exponents = -durations[:, None] * eigenvalues
    exponential = np.exp(exponents)
    props = (vectors * exponential[:, None, :]) @ transpose

    states = np.empty((stages + 1, len(q0)))
    states[0] = q0
    for k in range(stages):
        states[k + 1] = props[k] @ states[k]
    value, gradient = kl_value_gradient(states[-1])
    adjoints = np.empty_like(states)
    adjoints[-1] = gradient
    for k in range(stages - 1, -1, -1):
        adjoints[k] = props[k].T @ adjoints[k + 1]

    difference = exponents[:, :, None] - exponents[:, None, :]
    ratio = np.ones_like(difference)
    np.divide(np.expm1(difference), difference, out=ratio, where=np.abs(difference) > 1e-14)
    divided = exponential[:, None, :] * ratio
    transformed_laps = transpose[:, None] @ LE[None] @ vectors[:, None]
    forward = np.einsum("kij,ki->kj", vectors, states[:-1])
    backward = np.einsum("kij,ki->kj", vectors, adjoints[1:])
    control_gradient = -durations[:, None] * np.einsum(
        "ki,kij,keij,kj->ke", backward, divided, transformed_laps, forward
    )
    duration_gradient = -np.einsum("ki,kij,kj->k", adjoints[1:], laps, states[1:])
    return value, control_gradient, duration_gradient, states[-1]
