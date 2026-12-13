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
"""RateSchedule: a rate expression integrated over a stage window, and its inverse."""

import logging

import numpy as np
import pytest

from inference_perf.utils.numeric import rate_schedule as rate_schedule_mod
from inference_perf.utils.numeric.expression import Expression
from inference_perf.utils.numeric.rate_schedule import RateSchedule


# Builds a schedule from a rate string over a window of `duration` seconds.
def _schedule(rate: str, duration: float) -> RateSchedule:
    return RateSchedule(Expression(rate, allow_random=False, minimum=0, duration=duration), duration)


# Constant rate 4 over 60s: total 240, mean 4, and both directions are exact linear maps
# (cumulative(15) = 60, inverse(60) = 15), with no grid involved.
def test_constant_rate_is_exact() -> None:
    schedule = _schedule("4", 60)
    assert schedule.is_constant
    assert schedule.total == 240.0
    assert schedule.expected_requests == 240
    assert schedule.mean_rate == 4.0
    assert float(schedule.cumulative(15.0)) == 60.0
    assert float(schedule.inverse(60.0)) == 15.0


# Linear ramp rate = t over 10s: total = 10^2/2 = 50, mean 5, cumulative(t) = t^2/2,
# so inverse(12.5) = 5. The trapezoid rule is exact for a linear rate.
def test_linear_ramp_integrates_exactly() -> None:
    schedule = _schedule("t", 10)
    assert not schedule.is_constant
    assert schedule.total == pytest.approx(50.0)
    assert schedule.expected_requests == 50
    assert schedule.mean_rate == pytest.approx(5.0)
    assert float(schedule.cumulative(4.0)) == pytest.approx(8.0)
    assert float(schedule.inverse(12.5)) == pytest.approx(5.0)


# Sinusoidal rate 10 + 5*sin(t) over 2*pi seconds: the sine integrates to zero over a full
# period, so total = 20*pi (about 62.83), within the grid's error.
def test_sinusoid_total_matches_closed_form() -> None:
    schedule = _schedule("10 + 5*sin(t)", 2 * np.pi)
    assert schedule.total == pytest.approx(20 * np.pi, rel=1e-5)


# inverse undoes cumulative: for rate 2 + t/10 over 30s, mapping 7 times through
# cumulative and back returns the same 7 times.
def test_inverse_round_trips_cumulative() -> None:
    schedule = _schedule("2 + t/10", 30)
    times = np.linspace(0.5, 29.5, 7)
    np.testing.assert_allclose(schedule.inverse(schedule.cumulative(times)), times, atol=1e-6)


# A time-varying schedule stops at its window: for the ramp rate = t over 10s (total 50), a time
# 5s past the end still reads 50 requests, and a count of 75 reads as the window end, 10s.
def test_schedule_stops_at_the_window() -> None:
    ramp = _schedule("t", 10)
    assert float(ramp.cumulative(15.0)) == pytest.approx(50.0)
    assert float(ramp.inverse(75.0)) == pytest.approx(10.0)


# A random rate, Uniform(1, 2) over 10s, is refused with "A rate is never random".
def test_random_rate_rejected() -> None:
    with pytest.raises(ValueError, match="A rate is never random"):
        RateSchedule(Expression("Uniform(1, 2)"), 10)


# A rate that goes negative inside the window is refused. Here the range can't be proven
# at construction (no minimum given), so the grid catches it: 5 - t is negative after t=5.
def test_negative_rate_rejected_on_the_grid() -> None:
    with pytest.raises(ValueError, match="negative"):
        RateSchedule(Expression("5 - t"), 10)


# send_times places request k where the area reaches k, one time per expected request. Constant
# rate 4 over 2s gives 0.25, 0.5, ... 2.0. The ramp rate = t over 10s gives sqrt(2k) for k = 1..50,
# ending at 10. A zero rate gives no times.
def test_send_times_are_where_the_area_reaches_each_request() -> None:
    assert _schedule("4", 2).send_times() == pytest.approx([0.25 * k for k in range(1, 9)])
    ramp = _schedule("t", 10).send_times()
    assert len(ramp) == 50
    assert ramp == pytest.approx([np.sqrt(2 * k) for k in range(1, 51)], abs=1e-3)
    assert float(ramp[-1]) == 10.0
    assert len(_schedule("0", 10).send_times()) == 0


# The last send time never passes the window: rate 0.7 over 30s is 21 requests, and 21 / 0.7 is
# 30.000000000000004 in floating point, so the last time is held to exactly 30.
def test_send_times_stay_inside_the_window() -> None:
    times = _schedule("0.7", 30).send_times()
    assert len(times) == 21
    assert float(times[-1]) == 30.0


# A schedule knows whether its rate was written as an expression: "4" is one, the number 4 is not.
def test_is_expression_reads_how_the_rate_was_written() -> None:
    assert _schedule("4", 10).is_expression
    assert not RateSchedule(Expression(4, allow_random=False, minimum=0, duration=10), 10).is_expression


# A rate that decays to zero and stays zero for the rest of the stage fires its last request
# when the ramp hits zero, not at the end of the quiet tail: Max(0, 20 - t/3) over 90s ends at
# 60s and Max(0, 8 - t) over 60s ends at 8s. A mid-stage zero plateau also fires the request
# that completes before the pause at the start of the pause rather than at the end of it.
def test_inverse_and_send_times_place_requests_at_start_of_zero_plateau() -> None:
    cooldown = _schedule("Max(0, 20 - t/3)", 90)
    assert cooldown.expected_requests == 600
    assert float(cooldown.send_times()[-1]) == pytest.approx(60.0)

    short_decay = _schedule("Max(0, 8 - t)", 60)
    assert short_decay.expected_requests == 32
    assert float(short_decay.send_times()[-1]) == pytest.approx(8.0)

    mid_pause = _schedule("Piecewise((10, t <= 5), (0, t < 15), (10, True))", 20)
    assert float(mid_pause.inverse(float(mid_pause.cumulative(5.0)))) == pytest.approx(5.0)
    assert float(mid_pause.inverse(0.0)) == 0.0


# Both a constant zero rate and a time-varying zero rate refuse inverse().
def test_zero_schedule_inverse_raises() -> None:
    for rate in ("0", "0*t", "Max(0, -t)"):
        with pytest.raises(ValueError, match="zero rate"):
            _schedule(rate, 10).inverse(1.0)


# Non-finite, complex, or overflowing rate expressions raise ValueError at schedule construction
# instead of leaking OverflowError, KeyError, ComplexWarning, or NaN conversion errors.
@pytest.mark.parametrize(
    ("rate", "duration", "match"),
    [
        ("oo", 10, "not finite"),
        ("1/t", 10, "not finite"),
        ("1/(t - 5)**2", 10, "not finite"),
        ("2**t", 2000, "not finite|overflows"),
        ("sqrt(t - 5)", 10, "not finite"),
        ("sqrt(-1)", 10, "not real"),
        ("I", 10, "not real"),
        ("log(-1)", 10, "not real"),
        ("1/0", 10, "not real"),
        ("zoo", 10, "not real"),
        ("1 + I*t", 10, "not real"),
        ("sqrt(-1) + t", 10, "not real"),
        ("1e308", 10, "overflows"),
    ],
)
def test_non_finite_or_complex_rate_rejected(rate: str, duration: float, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        RateSchedule(Expression(rate, allow_random=False), duration)


# Step discontinuities in Piecewise and Heaviside expressions are resolved with one-sided
# breakpoint samples: a large step up schedules zero requests in the quiet window, a step down
# keeps its exact request count, and a sub-grid negative interval is caught and rejected.
def test_piecewise_and_heaviside_breakpoints_are_exact() -> None:
    step_up = _schedule("Piecewise((0, t < 30), (1000, True))", 60)
    assert step_up.expected_requests == 30000
    assert float(step_up.send_times()[0]) >= 30.0

    step_down = _schedule("Piecewise((20, t < 30), (2, True))", 60)
    assert step_down.expected_requests == 660
    assert step_down.total == pytest.approx(660.0)

    heaviside = _schedule("2 + 18*Heaviside(t - 30)", 60)
    assert heaviside.expected_requests == 660
    assert heaviside.total == pytest.approx(660.0)

    with pytest.raises(ValueError, match="outside the permitted range"):
        _schedule("Piecewise((-100, (t > 1) & (t < 1.009)), (10, True))", 60)
    with pytest.raises(ValueError, match="negative"):
        RateSchedule(Expression("Piecewise((-100, (t > 1) & (t < 1.009)), (10, True))", allow_random=False), 60)


# Constant string expressions get the same floating-point floor tolerance as varying expressions,
# while bare numeric rates keep plain int truncation. Sub-1 totals never round up to "1" in warnings.
def test_constant_string_floor_tolerance_and_sub_one_warning_precision() -> None:
    assert _schedule("1/49", 49).expected_requests == 1
    assert _schedule("0.29", 100).expected_requests == 29
    assert _schedule("0.29 + 0*t", 100).expected_requests == 29
    assert RateSchedule(Expression(0.29, allow_random=False, minimum=0, duration=100), 100).expected_requests == 28

    sub_one_expr = _schedule("0.9996/10", 10)
    assert sub_one_expr.expected_requests == 0
    assert sub_one_expr.zero_requests_reason is not None
    assert "0.9996" in sub_one_expr.zero_requests_reason
    assert "adds up to 1 requests" not in sub_one_expr.zero_requests_reason

    sub_one_float = RateSchedule(Expression(1 / 49, allow_random=False, minimum=0, duration=49), 49)
    assert sub_one_float.expected_requests == 0
    assert sub_one_float.zero_requests_reason is not None
    assert "adds up to 1 requests" not in sub_one_float.zero_requests_reason


# Constant and varying schedules clamp cumulative() to [0, duration] symmetrically, and
# mean_rate_until() returns the average over [0, min(elapsed, duration)] for early exits.
def test_cumulative_clamps_constant_and_mean_rate_until_averages_prefix() -> None:
    const = _schedule("4", 10)
    assert float(const.cumulative(15.0)) == 40.0
    assert float(const.cumulative(-2.0)) == 0.0
    assert const.mean_rate_until(0.0) == 4.0
    assert const.mean_rate_until(3.0) == 4.0

    ramp = _schedule("10*t", 300)
    assert ramp.mean_rate_until(1.0) == pytest.approx(5.0)
    assert ramp.mean_rate_until(300.0) == pytest.approx(1500.0)
    assert ramp.mean_rate_until(400.0) == pytest.approx(1500.0)
    assert ramp.mean_rate_until(0.0) == pytest.approx(0.0)


# Hitting the grid point cap logs a warning reporting the widened grid step.
def test_grid_point_cap_logs_warning(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(rate_schedule_mod, "_MAX_GRID_POINTS", 100)
    with caplog.at_level(logging.WARNING, logger="inference_perf.utils.numeric.rate_schedule"):
        schedule = _schedule("t", 10)
    assert schedule.expected_requests == 50
    assert "integration cap" in caplog.text


# Breakpoint solving handles multi-root periodic and absolute-value conditions, out-of-window and
# boundary roots, unsolvable relationals, tightly spaced breakpoints, and negative elapsed times.
def test_breakpoint_solver_edge_cases_and_negative_elapsed() -> None:
    periodic = _schedule("Piecewise((10, sin(t) > 0), (0, True))", 2 * np.pi)
    assert periodic.total == pytest.approx(10 * np.pi, abs=1e-3)
    assert periodic.expected_requests == 31

    windowed = _schedule("Piecewise((10, Abs(t - 5) < 1), (0, True))", 10)
    assert windowed.total == pytest.approx(20.0, abs=1e-4)
    assert windowed.expected_requests == 20
    assert float(windowed.send_times()[0]) >= 4.0
    assert float(windowed.send_times()[-1]) <= 6.0

    assert _schedule("Piecewise((10, t < 100), (20, True))", 10).expected_requests == 100
    assert _schedule("Piecewise((10, t > 0), (0, True))", 5).expected_requests == 50

    unsolvable = _schedule("Piecewise((10, exp(t) + t < 5), (20, True))", 5)
    assert 50 < unsolvable.expected_requests < 100

    tight = _schedule("Piecewise((0, (t > 1) & (t < 1 + 1e-12)), (10, True))", 10)
    assert tight.expected_requests == 100

    ramp = _schedule("5 + 10*t", 10)
    assert ramp.mean_rate_until(-0.5) == pytest.approx(5.0)
