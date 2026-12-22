# Copyright 2026 The Kubernetes Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A request rate over stage time, integrated so load timers can schedule against it.

A stage's rate is an :class:`Expression` in stage time ``t``. The load timers
need two things from it: how many requests the stage expects (the integral of
the rate over the dispatch window) and when the k-th request is due (the
inverse of that integral). :class:`RateSchedule` precomputes both once per
stage. A constant rate takes an exact closed form, so constant stages schedule
exactly as they did before rates could vary.
"""

from __future__ import annotations

import logging
import math
import warnings
from typing import Union

import numpy as np
import sympy
from numpy.typing import NDArray
from sympy.core.relational import Relational

from inference_perf.utils.numeric.expression import Expression
from inference_perf.utils.numeric.expression.expression import _T
from inference_perf.utils.numeric.expression.sympy_types import SympyNode, SympyRelational

logger = logging.getLogger(__name__)


def random_rate_error(raw: Union[str, int, float]) -> str:
    """The message for a rate that draws from a distribution."""
    return (
        f"Rate {raw!r} is random. A rate is never random. For random arrivals set request_interval instead, "
        'such as request_interval: "Exponential(10)".'
    )


# Grid spacing for integrating a time-varying rate, in seconds, and a cap on the
# number of grid points so a very long stage can't allocate without bound.
_GRID_STEP = 0.01
_MAX_GRID_POINTS = 1_000_000
_BREAKPOINT_EPS_REL = 1e-11
_MAX_SOLVED_BREAKPOINTS = 10_000


def _format_sub_one_total(total: float) -> str:
    """Format a sub-1 request total with enough precision that it never rounds up to ``1``."""
    for precision in (6, 12, 17):
        formatted = f"{total:.{precision}g}"
        if formatted != "1":
            return formatted
    return f"{total:.17g}"


def _extract_finite_roots(solution: SympyNode, duration: float, roots: list[float]) -> None:
    if isinstance(solution, sympy.FiniteSet):
        if len(solution) > _MAX_SOLVED_BREAKPOINTS:
            return
        for item in solution:
            try:
                value = float(item.evalf())
            except (TypeError, ValueError):
                continue
            if math.isfinite(value) and 0.0 <= value <= duration:
                roots.append(value)
    elif isinstance(solution, sympy.Union):
        for part in solution.args:
            _extract_finite_roots(part, duration, roots)


def _expression_breakpoints(rate: Expression, duration: float) -> list[float]:
    """Find candidate discontinuity points of ``Piecewise`` and ``Heaviside`` atoms in ``[0, duration]``."""
    expr = rate._expr
    equations: list[object] = []
    for rel in expr.atoms(Relational):
        if isinstance(rel, SympyRelational):
            equations.append(sympy.Add(rel.lhs, -rel.rhs))
    for heaviside in expr.atoms(sympy.Heaviside):
        if heaviside.args:
            equations.append(heaviside.args[0])
    if not equations:
        return []

    domain = sympy.Interval(0, sympy.Float(duration))
    roots: list[float] = []
    for eq in equations:
        try:
            solution = sympy.solveset(eq, _T, domain=domain)
        except Exception:
            continue
        _extract_finite_roots(solution, duration, roots)
    return sorted(set(roots))


def _build_integration_grid(duration: float, breakpoints: list[float]) -> NDArray[np.float64]:
    requested_points = max(math.ceil(duration / _GRID_STEP), 1) + 1
    if requested_points > _MAX_GRID_POINTS:
        actual_step = duration / (_MAX_GRID_POINTS - 1)
        logger.warning(
            "Rate schedule over %gs hits the %d-point integration cap; grid step widened from %gs to %.4gs.",
            duration,
            _MAX_GRID_POINTS,
            _GRID_STEP,
            actual_step,
        )
        points = _MAX_GRID_POINTS
    else:
        points = requested_points
    base_grid = np.linspace(0.0, duration, points)
    if not breakpoints:
        return base_grid

    # Augment the uniform grid with one-sided neighborhoods around every
    # breakpoint and midpoints between consecutive breakpoints so step edges
    # stay sharp and sub-grid intervals are still sampled for negativity.
    anchors = sorted({0.0, duration, *breakpoints})
    extra: list[float] = []
    for idx, tb in enumerate(anchors):
        extra.append(tb)
        eps = _BREAKPOINT_EPS_REL * max(1.0, abs(tb))
        if idx > 0:
            left_gap = tb - anchors[idx - 1]
            left_eps = min(eps, left_gap / 4.0)
            if left_eps > 0.0:
                extra.append(tb - left_eps)
            extra.append((anchors[idx - 1] + tb) / 2.0)
        if idx + 1 < len(anchors):
            right_gap = anchors[idx + 1] - tb
            right_eps = min(eps, right_gap / 4.0)
            if right_eps > 0.0:
                extra.append(tb + right_eps)
    return np.unique(np.concatenate((base_grid, np.asarray(extra, dtype=np.float64))))


def _evaluate_real(
    expression: Expression,
    t: Union[float, NDArray[np.float64]],
    *,
    label: str = "Rate",
) -> NDArray[np.float64]:
    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            try:
                values = expression.evaluate(t)
            except (TypeError, KeyError, np.exceptions.ComplexWarning) as exc:
                raise ValueError(f"{label} {expression.raw!r} is not real.") from exc
    if np.iscomplexobj(values):
        raise ValueError(f"{label} {expression.raw!r} is not real.")
    return values


def integration_grid(duration: float, expression: Union[Expression, None] = None) -> NDArray[np.float64]:
    """The stage times a time-varying schedule is evaluated at, from 0 to ``duration`` inclusive."""
    breakpoints = _expression_breakpoints(expression, duration) if expression is not None else []
    return _build_integration_grid(duration, breakpoints)


class RateSchedule:
    """Cumulative request intensity of a rate expression over ``[0, duration]``.

    Args:
        rate: Requests per second, which may vary with stage time ``t``. Never
            random, and nonnegative over the window.
        duration: Length of the dispatch window in seconds.

    A schedule covers the window and nothing past it: a time after
    ``duration`` reads as ``duration``, a time before ``0`` reads as ``0``, and
    a count above the total reads as the total.
    """

    def __init__(self, rate: Expression, duration: float) -> None:
        if rate.is_random:
            raise ValueError(random_rate_error(rate.raw))
        if duration <= 0:
            raise ValueError(f"duration must be positive, got {duration}.")
        self.rate = rate
        self.duration = float(duration)
        self._constant: Union[float, None] = None
        if rate.is_constant:
            raw_constant = _evaluate_real(rate, 0.0)
            constant = float(raw_constant)
            if not math.isfinite(constant):
                raise ValueError(f"Rate {rate.raw!r} is not finite.")
            if constant < 0:
                raise ValueError(f"Rate {rate.raw!r} is negative.")
            total = constant * self.duration
            if not math.isfinite(total):
                raise ValueError(f"Rate {rate.raw!r} overflows over {self.duration:g}s.")
            self._constant = constant
            self._total = total
            return

        breakpoints = _expression_breakpoints(rate, self.duration)
        self._grid = _build_integration_grid(self.duration, breakpoints)
        values = _evaluate_real(rate, self._grid)
        if not bool(np.all(np.isfinite(values))):
            index = int(np.argmax(~np.isfinite(values)))
            raise ValueError(f"Rate {rate.raw!r} is not finite at t={float(self._grid[index]):g}.")
        if bool(np.any(values < 0)):
            index = int(np.argmax(values < 0))
            raise ValueError(f"Rate {rate.raw!r} is negative at t={float(self._grid[index]):g}.")
        with np.errstate(over="ignore"):
            # Cumulative trapezoid: requests expected by each grid time.
            steps = np.diff(self._grid) * (values[1:] + values[:-1]) / 2.0
            self._cumulative = np.concatenate(([0.0], np.cumsum(steps)))
        self._total = float(self._cumulative[-1])
        if not math.isfinite(self._total):
            raise ValueError(f"Rate {rate.raw!r} overflows over {self.duration:g}s.")

    @property
    def zero_requests_reason(self) -> Union[str, None]:
        """Why the stage sends zero requests, for a warning, or None when it sends some."""
        if self.expected_requests > 0:
            return None
        if self._total <= 0:
            return f"its rate {self.rate.raw!r} is zero for the whole stage"
        return (
            f"its rate {self.rate.raw!r} adds up to {_format_sub_one_total(self._total)} requests "
            f"over {self.duration:g}s, which is less than one request"
        )

    @property
    def is_constant(self) -> bool:
        return self._constant is not None

    @property
    def constant_rate(self) -> float:
        """The rate of a constant schedule. Raises for a time-varying one."""
        if self._constant is None:
            raise ValueError(f"Rate {self.rate.raw!r} varies with t.")
        return self._constant

    @property
    def total(self) -> float:
        """Expected requests over the window: the integral of the rate."""
        return self._total

    @property
    def expected_requests(self) -> int:
        """Requests a stage dispatches: the integral, truncated like ``int(rate * duration)``.

        An expression whose total lands a hair under a whole number (e.g.
        ``49.99999999`` for a ramp whose exact integral is ``50``, or ``1/49``
        over ``49s``) counts as that number. A bare numeric rate keeps the
        plain truncation it always had.
        """
        if not self.is_expression:
            return int(self._total)
        return math.floor(self._total + 1e-9 * max(1.0, self._total))

    @property
    def mean_rate(self) -> float:
        """Average requests per second over the window, the figure reports carry."""
        return self._total / self.duration

    def mean_rate_until(self, elapsed: float) -> float:
        """Average requests per second over ``[0, min(elapsed, duration)]``.

        Used when a stage exits before its full window (measured stop
        condition, timeout, circuit breaker, or signal) so reports record the
        rate actually offered rather than the unreached tail of the schedule.
        """
        if self._constant is not None:
            return self._constant
        window = min(float(elapsed), self.duration)
        if window <= 0.0:
            return float(_evaluate_real(self.rate, 0.0))
        return float(self.cumulative(window)) / window

    @property
    def is_expression(self) -> bool:
        """True when the rate was written as an expression string, even a constant one such as ``"10"``."""
        return isinstance(self.rate.raw, str)

    def send_times(self) -> NDArray[np.float64]:
        """Stage times of the stage's requests with no jitter: request k where the area under the rate reaches k.

        One time per expected request. The last is held to the end of the
        window, where rounding could otherwise put it a hair past.
        """
        count = self.expected_requests
        if count == 0:
            return np.empty(0, dtype=np.float64)
        times = self.inverse(np.arange(1, count + 1, dtype=np.float64))
        return np.asarray(np.minimum(times, self.duration), dtype=np.float64)

    def cumulative(self, t: Union[float, NDArray[np.float64]]) -> NDArray[np.float64]:
        """Expected requests dispatched by stage time ``t``."""
        times = np.clip(np.asarray(t, dtype=np.float64), 0.0, self.duration)
        if self._constant is not None:
            return np.asarray(times * self._constant, dtype=np.float64)
        return np.asarray(np.interp(times, self._grid, self._cumulative), dtype=np.float64)

    def inverse(self, u: Union[float, NDArray[np.float64]]) -> NDArray[np.float64]:
        """Stage time by which ``u`` requests are expected: the inverse of :meth:`cumulative`."""
        counts = np.asarray(u, dtype=np.float64)
        if self._constant is not None:
            if self._constant == 0:
                raise ValueError("A zero rate never reaches any request count.")
            return counts / self._constant
        if self._total <= 0:
            raise ValueError("A zero rate never reaches any request count.")
        scalar = counts.ndim == 0
        flat = np.atleast_1d(counts)
        clamped = np.clip(flat, 0.0, self._total)
        # Left inverse: the earliest grid point where cumulative >= count, so a
        # zero-rate plateau (including a cooldown tail) fires when the count is
        # reached rather than after the quiet interval ends.
        idx = np.searchsorted(self._cumulative, clamped, side="left")
        out = np.empty_like(clamped, dtype=np.float64)
        zero_mask = idx == 0
        out[zero_mask] = self._grid[0]
        pos_mask = ~zero_mask
        pos_idx = idx[pos_mask]
        c0 = self._cumulative[pos_idx - 1]
        c1 = self._cumulative[pos_idx]
        t0 = self._grid[pos_idx - 1]
        t1 = self._grid[pos_idx]
        out[pos_mask] = t0 + (clamped[pos_mask] - c0) / (c1 - c0) * (t1 - t0)
        return np.asarray(out[0], dtype=np.float64) if scalar else out
