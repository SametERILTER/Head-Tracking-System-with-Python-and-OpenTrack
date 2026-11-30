"""Signal processing filters and non-linear response curves for 6-DoF head tracking."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

AXES: Tuple[str, ...] = ("yaw", "pitch", "roll", "x", "y", "z")


class OneEuroFilter:
    """Adaptive speed-based low-pass filter (Casiez et al., CHI 2012)."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    @staticmethod
    def _smoothing_factor(dt: float, cutoff: float) -> float:
        r = 2.0 * math.pi * cutoff * dt
        return r / (r + 1.0)

    def update_params(self, min_cutoff: float, beta: float, d_cutoff: float | None = None) -> None:
        """Update filter parameters on the fly without resetting state."""
        self.min_cutoff = max(0.01, float(min_cutoff))
        self.beta = max(0.0, float(beta))
        if d_cutoff is not None:
            self.d_cutoff = max(0.01, float(d_cutoff))

    def reset(self) -> None:
        """Clear internal filter state."""
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def __call__(self, x: float, t: float) -> float:
        val = float(x)
        ts = float(t)
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = val
            self._dx_prev = 0.0
            self._t_prev = ts
            return val

        dt = max(ts - self._t_prev, 1e-6)
        self._t_prev = ts

        dx = (val - self._x_prev) / dt
        a_d = self._smoothing_factor(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._smoothing_factor(dt, cutoff)
        x_hat = a * val + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


class PoseFilterBank:
    """Manages a OneEuroFilter per 6-DoF axis."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0) -> None:
        self._filters: Dict[str, OneEuroFilter] = {
            axis: OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
            for axis in AXES
        }

    def update_params(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0) -> None:
        for flt in self._filters.values():
            flt.update_params(min_cutoff, beta, d_cutoff)

    def reset(self) -> None:
        for flt in self._filters.values():
            flt.reset()

    def filter_pose(self, raw_pose: Dict[str, float], timestamp: float) -> Dict[str, float]:
        return {axis: self._filters[axis](raw_pose[axis], timestamp) for axis in AXES}


class ResponseCurve:
    """Continuous deadzone + power-law non-linear mapping curve."""

    def __init__(
        self,
        deadzone: float = 0.8,
        limit: float = 12.0,
        max_output: float = 80.0,
        exponent: float = 1.6,
    ) -> None:
        self.deadzone = max(0.0, float(deadzone))
        self.limit = max(0.5, float(limit))
        self.max_output = max(1.0, float(max_output))
        self.exponent = max(0.2, float(exponent))

    def map_value(self, value: float) -> float:
        """Map an input angle (deg) through deadzone and non-linear curve."""
        mag = abs(value)
        if mag <= self.deadzone:
            return 0.0

        span = max(self.limit - self.deadzone, 1e-6)
        norm = min((mag - self.deadzone) / span, 1.0)
        out = (norm ** self.exponent) * self.max_output
        return out if value >= 0.0 else -out

    def sample_curve(self, num_points: int = 81) -> Tuple[List[float], List[float]]:
        """Generate (x, y) points across [-limit, +limit] for UI plotting."""
        if num_points < 3:
            num_points = 3
        xs: List[float] = []
        ys: List[float] = []
        step = (2.0 * self.limit) / (num_points - 1)
        for i in range(num_points):
            x = -self.limit + i * step
            xs.append(x)
            ys.append(self.map_value(x))
        return xs, ys
