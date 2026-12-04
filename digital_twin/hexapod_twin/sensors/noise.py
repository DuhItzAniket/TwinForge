"""Small, allocation-light noise and signal models used by the simulated sensors.

All models take an explicit ``numpy.random.Generator`` so every sensor is
reproducible from its seed.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np


class GaussMarkov:
    """First-order Gauss-Markov (exponentially correlated) process.

    x[k+1] = a x[k] + sqrt(1 - a^2) sigma w,  a = exp(-dt / tau)

    The stationary standard deviation is ``sigma`` and the correlation time ``tau``;
    this is the textbook model for GNSS position error, gyro/compass bias drift, etc.
    """

    def __init__(self, sigma, tau_s: float, rng: np.random.Generator, dim: int = 1, x0=None):
        self.sigma = np.broadcast_to(np.asarray(sigma, float), (dim,)).copy()
        self.tau = max(1e-6, float(tau_s))
        self.rng = rng
        self.dim = dim
        self.x = (rng.standard_normal(dim) * self.sigma) if x0 is None else np.asarray(x0, float).copy()

    def step(self, dt: float) -> np.ndarray:
        a = math.exp(-max(0.0, dt) / self.tau)
        self.x = a * self.x + math.sqrt(max(0.0, 1.0 - a * a)) * self.sigma * self.rng.standard_normal(self.dim)
        return self.x


class RandomWalk:
    """Integrated white noise (bias instability / drift), rate ``sigma_per_sqrt_s``."""

    def __init__(self, sigma_per_sqrt_s, rng: np.random.Generator, dim: int = 1):
        self.s = np.broadcast_to(np.asarray(sigma_per_sqrt_s, float), (dim,)).copy()
        self.rng = rng
        self.dim = dim
        self.x = np.zeros(dim)

    def step(self, dt: float) -> np.ndarray:
        self.x = self.x + self.s * math.sqrt(max(0.0, dt)) * self.rng.standard_normal(self.dim)
        return self.x


class FirstOrderLag:
    """y' = (u - y) / tau (sensor time constant), exact discretisation."""

    def __init__(self, tau_s: float, y0=None):
        self.tau = max(1e-9, float(tau_s))
        self.y = None if y0 is None else np.asarray(y0, float)

    def step(self, u, dt: float):
        u = np.asarray(u, float)
        if self.y is None:
            self.y = u.copy() if u.shape else u
            return self.y
        a = 1.0 - math.exp(-max(0.0, dt) / self.tau)
        self.y = self.y + a * (u - self.y)
        return self.y


def quantize(x, lsb: float):
    """Round to the nearest multiple of ``lsb`` (ADC / register resolution)."""
    if lsb <= 0:
        return x
    return np.round(np.asarray(x, float) / lsb) * lsb


def saturate(x, lo: float, hi: float):
    return np.clip(x, lo, hi)


def gaussian(rng: np.random.Generator, sigma, size=None):
    return rng.normal(0.0, sigma, size) if np.any(np.asarray(sigma) > 0) else (0.0 if size is None else np.zeros(size))


def dropout(rng: np.random.Generator, p: float, size=None):
    """Boolean mask: True where the sample is LOST (probability p)."""
    if p <= 0:
        return False if size is None else np.zeros(size, dtype=bool)
    return rng.random(size) < p


def running_stats_update(state: Optional[dict], x: float) -> dict:
    """Welford running mean/variance (used by tests and the dashboard)."""
    if state is None:
        state = {"n": 0, "mean": 0.0, "m2": 0.0}
    state["n"] += 1
    d = x - state["mean"]
    state["mean"] += d / state["n"]
    state["m2"] += d * (x - state["mean"])
    return state
