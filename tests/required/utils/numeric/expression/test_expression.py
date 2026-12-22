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
import math
import numpy as np
import pytest
import sympy

from inference_perf.utils.numeric.expression import Expression
from inference_perf.utils.numeric.expression.expression import _T, _interval


class TestConstant:
    def test_int(self) -> None:
        expr = Expression(10)
        assert expr.is_constant
        assert not expr.is_random
        assert expr.sample() == 10.0

    def test_float_string(self) -> None:
        assert Expression("3.5").sample() == 3.5

    def test_t_does_not_affect_constant(self) -> None:
        assert Expression("10").sample(t=100) == 10.0

    def test_size_broadcasts(self) -> None:
        result = Expression("7").sample(size=4)
        assert isinstance(result, np.ndarray)
        assert result.tolist() == [7.0, 7.0, 7.0, 7.0]


class TestTimeVarying:
    def test_linear(self) -> None:
        expr = Expression("10 + t")
        assert expr.free_symbols == {"t"}
        assert expr.sample(t=0) == 10.0
        assert expr.sample(t=5) == 15.0

    def test_division(self) -> None:
        assert Expression("t / 2").sample(t=10) == 5.0

    def test_oscillating(self) -> None:
        expr = Expression("10 + 5*sin(2*pi*t/60)")
        assert expr.sample(t=0) == pytest.approx(10.0)
        assert expr.sample(t=15) == pytest.approx(15.0)

    def test_requires_t_when_missing(self) -> None:
        with pytest.raises(ValueError):
            Expression("10 + t").sample()


class TestVariablePermissions:
    def test_t_disallowed(self) -> None:
        with pytest.raises(ValueError):
            Expression("10 + t", allow_time=False)

    def test_t_allowed_by_default(self) -> None:
        assert Expression("10 + t").sample(t=1) == 11.0

    def test_only_t_is_a_valid_variable(self) -> None:
        with pytest.raises(ValueError):
            Expression("10 + x")

    def test_invalid_bareword_is_disallowed_symbol(self) -> None:
        with pytest.raises(ValueError):
            Expression("invalid_expr")

    def test_unknown_function_rejected(self) -> None:
        with pytest.raises(ValueError):
            Expression("InvalidDist(10)")

    def test_unparseable(self) -> None:
        with pytest.raises((ValueError, TypeError)):
            Expression("10 +* 2")

    # '1, 2' parses to a Python tuple and '[1]' to a list. Both are rejected as not a numeric value,
    # where they used to fail with AttributeError: 'tuple' object has no attribute 'atoms'.
    @pytest.mark.parametrize("raw", ["1, 2", "[1]"])
    def test_tuple_or_list_rejected(self, raw: str) -> None:
        with pytest.raises(ValueError, match="is not a numeric value"):
            Expression(raw)


class TestRandom:
    def test_normal_returns_float(self) -> None:
        expr = Expression("Normal(512, 200)")
        assert expr.is_random
        assert isinstance(expr.sample(), float)

    def test_uniform_in_support(self) -> None:
        val = Expression("Uniform(10, 50)").sample(rng=np.random.default_rng(0))
        assert 10 <= val <= 50

    def test_poisson(self) -> None:
        assert isinstance(Expression("Poisson(10)").sample(), float)

    def test_random_disallowed(self) -> None:
        with pytest.raises(ValueError):
            Expression("Normal(10, 2)", allow_random=False)

    def test_size_returns_array(self) -> None:
        result = Expression("Uniform(10, 50)").sample(size=100, rng=np.random.default_rng(1))
        assert isinstance(result, np.ndarray)
        assert result.shape == (100,)
        assert result.min() >= 10 and result.max() <= 50

    def test_reproducible_with_seed(self) -> None:
        a = Expression("Normal(10, 2)").sample(size=50, rng=np.random.default_rng(42))
        b = Expression("Normal(10, 2)").sample(size=50, rng=np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)

    def test_mixed_time_and_random(self) -> None:
        # 10 + Normal(0, 1) shifted by t; just needs to produce a float.
        expr = Expression("10 + t + Normal(0, 1)")
        assert expr.is_random
        assert isinstance(expr.sample(t=5, rng=np.random.default_rng(0)), float)

    def test_distribution_beyond_legacy_fast_path(self) -> None:
        # Rayleigh has no row in the distribution table, so it is rejected by
        # name when parsed. It used to be served by sympy's numpy dispatcher.
        with pytest.raises(ValueError, match="Distribution 'Rayleigh' is not supported"):
            Expression("Rayleigh(2)")


class TestRangeValidation:
    def test_constant_out_of_range_rejected(self) -> None:
        with pytest.raises(ValueError):
            Expression("-5", minimum=0)

    def test_constant_within_range_ok(self) -> None:
        assert Expression("5", minimum=0, maximum=10).sample() == 5.0

    def test_time_varying_provably_out_of_range_rejected(self) -> None:
        # 10 + 5*sin(...) dips to 5 over the domain; min=8 is violated.
        with pytest.raises(ValueError):
            Expression("10 + 5*sin(2*pi*t/60)", minimum=8, duration=120)

    def test_time_varying_provably_in_range_ok(self) -> None:
        # Range over [0, 120] is [5, 15]; bounds [0, 20] contain it.
        expr = Expression("10 + 5*sin(2*pi*t/60)", minimum=0, maximum=20, duration=120)
        assert expr.sample(t=0) == pytest.approx(10.0)

    def test_unbounded_support_random_rejected(self) -> None:
        # Normal has support (-oo, oo); a non-negative rate is impossible to guarantee.
        with pytest.raises(ValueError):
            Expression("Normal(10, 2)", minimum=0)

    def test_bounded_support_random_ok(self) -> None:
        # Uniform(10, 50) support is within [0, 100].
        expr = Expression("Uniform(10, 50)", minimum=0, maximum=100)
        assert 10 <= expr.sample(rng=np.random.default_rng(0)) <= 50

    def test_deterministic_undecided_raises_at_sample_time(self) -> None:
        # No duration given, so the t range can't be proven up front; the
        # negative value surfaces when sampled.
        expr = Expression("10 - t", minimum=0)
        assert expr.sample(t=5) == 5.0
        with pytest.raises(ValueError):
            expr.sample(t=20)

    def test_min_greater_than_max_rejected(self) -> None:
        with pytest.raises(ValueError):
            Expression("5", minimum=10, maximum=0)


class TestClipPolicy:
    """Bounds assert by default; ``clip=True`` opts random draws into truncation."""

    def test_clip_clamps_bare_rv_with_unbounded_support(self) -> None:
        # Without clip this exact expression is rejected at construction
        # (see test_unbounded_support_random_rejected).
        expr = Expression("Normal(512, 200)", minimum=0, clip=True)
        result = expr.sample(size=500, rng=np.random.default_rng(0))
        assert isinstance(result, np.ndarray)
        assert result.min() >= 0

    def test_clip_clamps_transformed_rv(self) -> None:
        expr = Expression("100 + 50*Normal(0, 1)", minimum=0, maximum=120, clip=True)
        result = expr.sample(size=500, rng=np.random.default_rng(3))
        assert isinstance(result, np.ndarray)
        assert result.min() >= 0
        assert result.max() <= 120

    def test_random_undecided_without_clip_raises_on_out_of_range_draw(self) -> None:
        # Transformed randomness is statically undecidable, so construction
        # succeeds; every draw lands in [10, 11] and violates maximum=5.
        expr = Expression("Uniform(0, 1) + 10", maximum=5)
        with pytest.raises(ValueError, match="outside the permitted range .* Keep it in range"):
            expr.sample(size=10, rng=np.random.default_rng(0))

    def test_random_undecided_without_clip_in_range_ok(self) -> None:
        expr = Expression("Uniform(0, 1) + 10", minimum=0, maximum=20)
        val = expr.sample(rng=np.random.default_rng(0))
        assert 10 <= val <= 11

    def test_clip_rejects_provably_disjoint_support(self) -> None:
        # Uniform(10, 20) never intersects (-oo, 5]; clipping would collapse
        # every draw to the bound, which is a config error even with clip.
        with pytest.raises(ValueError):
            Expression("Uniform(10, 20)", maximum=5, clip=True)

    def test_clip_requires_bounds(self) -> None:
        with pytest.raises(ValueError):
            Expression("Normal(0, 1)", clip=True)

    def test_clip_never_clamps_deterministic_values(self) -> None:
        # A deterministic out-of-range value is a config error regardless of
        # clip: provable violations raise at construction, time-varying ones
        # at sample time.
        with pytest.raises(ValueError):
            Expression("-5", minimum=0, clip=True)
        expr = Expression("10 - t", minimum=0, clip=True)
        assert expr.sample(t=5) == 5.0
        with pytest.raises(ValueError):
            expr.sample(t=20)


class TestSympyInternalsFence:
    """Fail loudly if a sympy upgrade breaks the internals the fast path leans on.

    The first fence guards the compiled skeleton every random draw goes
    through. The second guards constructor discovery: if sympy reshapes its
    distribution constructors, a supported distribution would stop parsing.
    """

    def test_numpy_fast_path_compiled(self) -> None:
        # sampling no longer imports sympy's do_sample_numpy and has no symbolic
        # fallback, so the fence is the compiled skeleton and one leaf per draw.
        expr = Expression("Normal(0, 1) + Uniform(0, 1) + t")
        assert len(expr._random_leaves) == 2
        assert expr._lambdified is not None

    def test_distribution_constructors_discovered(self) -> None:
        from inference_perf.utils.numeric.expression import expression as mod

        for name in ("Normal", "Uniform", "Poisson", "Exponential", "LogNormal", "Gamma"):
            assert name in mod._DISTRIBUTION_CTORS, f"sympy.stats constructor discovery lost {name}"


# evaluate(): vectorized evaluation of a deterministic expression over an array
# of times. Inputs are a constant, a function of t, and a random expression;
# expected: values match sample() at each t, constants broadcast to the input
# shape, random expressions are refused, and an unprovable bound still raises.
class TestEvaluate:
    def test_matches_sample_at_each_time(self) -> None:
        expr = Expression("10 + 5*sin(t)")
        times = np.linspace(0.0, 60.0, 7)
        expected = np.array([float(expr.sample(t=float(x))) for x in times])
        assert np.allclose(expr.evaluate(times), expected)

    def test_constant_broadcasts_to_input_shape(self) -> None:
        values = Expression("4").evaluate(np.zeros(5))
        assert values.shape == (5,)
        assert np.all(values == 4.0)

    def test_scalar_time_returns_zero_dim_array(self) -> None:
        assert float(Expression("2*t").evaluate(3.0)) == 6.0

    def test_random_expression_rejected(self) -> None:
        with pytest.raises(ValueError, match="random"):
            Expression("Normal(0, 1)").evaluate(np.zeros(3))

    def test_unprovable_bound_checked_over_the_array(self) -> None:
        # No duration, so the range of 10 - t can't be proven at construction
        # and the minimum of 0 is checked per value: t=20 gives -10.
        expr = Expression("10 - t", minimum=0)
        with pytest.raises(ValueError, match="t=20"):
            expr.evaluate(np.array([0.0, 5.0, 20.0]))


# A bare 't' (and '1*t', which sympy folds back to 't') is a numeric value, not a
# condition, even though sympy's Symbol subclasses Boolean. Expected: both construct,
# and evaluate at t=3 gives 3.
@pytest.mark.parametrize("raw", ["t", "1*t"])
def test_bare_time_symbol_is_numeric(raw: str) -> None:
    assert float(Expression(raw).evaluate(3.0)) == 3.0


# bounds: provable (lower, upper) over every value. Inputs and expected bounds:
#   Min(LogNormal(6, 0.5), 4096) -> (0, 4096)     a capped long tail
#   Min(2*Uniform(10, 20), 30)   -> (20, 30)      arithmetic inside Min
#   Uniform(10, 20) + Uniform(0, 5) -> (10, 25)   sums of supports
#   128 + Poisson(64)            -> (128, inf)    unbounded above
#   Abs(Normal(0, 1))            -> (0, inf)      the skew_normal building block
#   Beta(2, 5)                   -> (0, 1)
#   5 + t/2 with duration 60     -> (5, 35);  without a duration -> (5, inf)
#   512                          -> (512, 512)
@pytest.mark.parametrize(
    ("raw", "duration", "expected"),
    [
        ("Min(LogNormal(6, 0.5), 4096)", None, (0.0, 4096.0)),
        ("Min(2*Uniform(10, 20), 30)", None, (20.0, 30.0)),
        ("Uniform(10, 20) + Uniform(0, 5)", None, (10.0, 25.0)),
        ("128 + Poisson(64)", None, (128.0, float("inf"))),
        ("Abs(Normal(0, 1))", None, (0.0, float("inf"))),
        ("Beta(2, 5)", None, (0.0, 1.0)),
        ("5 + t/2", 60.0, (5.0, 35.0)),
        ("5 + t/2", None, (5.0, float("inf"))),
        ("512", None, (512.0, 512.0)),
    ],
)
def test_bounds(raw: str, duration: float | None, expected: tuple[float, float]) -> None:
    assert Expression(raw, duration=duration).bounds == expected


# bounds is None when some node has no interval rule: a Piecewise over t. Expected: None, not a guess.
def test_bounds_undecidable() -> None:
    assert Expression("Piecewise((2, t < 30), (20, True))", duration=60).bounds is None


# bounds is sound: over 20000 draws of each random expression, every sample lies inside the proven bounds.
@pytest.mark.parametrize("raw", ["Min(LogNormal(6, 0.5), 4096)", "Min(2*Uniform(10, 20), 30)", "Abs(Normal(0, 1)) - 3"])
def test_bounds_contain_samples(raw: str) -> None:
    expr = Expression(raw)
    assert expr.bounds is not None
    lo, hi = expr.bounds
    samples = np.asarray(expr.sample(rng=np.random.default_rng(0), size=20000))
    assert lo <= samples.min() and samples.max() <= hi


# is_integer_valued, one case per branch: a whole constant, a fractional constant, an integer-support variable
# (Poisson), a finite-set variable (Binomial), a real-support variable (Normal), and floor() over one.
# Expected: True, False, True, True, False, True.
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("512", True),
        ("512.5", False),
        ("Poisson(2)", True),
        ("Binomial(10, 1/2)", True),
        ("Normal(512, 128)", False),
        ("floor(Normal(512, 128))", True),
    ],
)
def test_is_integer_valued(raw: str, expected: bool) -> None:
    assert Expression(raw).is_integer_valued is expected


# Arithmetic keeps or loses integrality the way it should. Poisson(2) + 1 and Min(Poisson(2), 20) stay whole,
# Poisson(2) / 2 and Poisson(2) * 1.5 do not. Expected: True, True, False, False.
@pytest.mark.parametrize(
    ("raw", "expected"),
    [("Poisson(2) + 1", True), ("Min(Poisson(2), 20)", True), ("Poisson(2) / 2", False), ("Poisson(2) * 1.5", False)],
)
def test_is_integer_valued_through_arithmetic(raw: str, expected: bool) -> None:
    assert Expression(raw).is_integer_valued is expected


# Non-real and infinite constants are not integers and must return False rather than raise TypeError:
# '1/0' (zoo), 'sqrt(-1)' (I), '1/0 + Poisson(2)' (simplifies to zoo), 'oo', '-oo', and 'nan' -> False.
@pytest.mark.parametrize("raw", ["1/0", "sqrt(-1)", "1/0 + Poisson(2)", "oo", "-oo", "nan"])
def test_is_integer_valued_non_real_or_infinite_is_false(raw: str) -> None:
    assert Expression(raw).is_integer_valued is False


# Constant integrality is exact past float's 2^53 precision limit and handles whole floats:
# '2000000000000000000000000000001/2' -> False, '2000000000000000000000000000002/2' -> True, '512.0' -> True.
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2000000000000000000000000000001/2", False),
        ("2000000000000000000000000000002/2", True),
        ("512.0", True),
    ],
)
def test_is_integer_valued_exact_constants(raw: str, expected: bool) -> None:
    assert Expression(raw).is_integer_valued is expected


# Stage time t is real, so roundings over t prove whole while unrounded t expressions do not:
# 'floor(128 + 2*t)', 'ceiling(t)', 'floor(t) + Poisson(2)' -> True; '128 + 2*t', 'floor(1/t)' -> False.
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("floor(128 + 2*t)", True),
        ("ceiling(t)", True),
        ("floor(t) + Poisson(2)", True),
        ("128 + 2*t", False),
        ("floor(1/t)", False),
    ],
)
def test_is_integer_valued_over_time(raw: str, expected: bool) -> None:
    assert Expression(raw).is_integer_valued is expected


# bounds read through floor/ceiling and a finite support: floor(Uniform(10, 90)) -> (10, 90),
# ceiling(Uniform(0, 2)) -> (0, 2), Binomial(10, 1/2) -> (0, 10).
@pytest.mark.parametrize(
    ("raw", "expected"),
    [("floor(Uniform(10, 90))", (10.0, 90.0)), ("ceiling(Uniform(0, 2))", (0.0, 2.0)), ("Binomial(10, 1/2)", (0.0, 10.0))],
)
def test_bounds_through_rounding_and_finite_support(raw: str, expected: tuple[float, float]) -> None:
    assert Expression(raw).bounds == expected


# is_within against [1, 100], one case per way to fail: inside, below, above, an open side, and no
# provable bounds. floor(Uniform(1, 100)) -> True; Min(Poisson(3), 50) -> False (can be 0); Uniform(50, 200) ->
# False; Min(Poisson(3), 100) with only a maximum -> True; a Piecewise mixture -> False (nothing proven).
@pytest.mark.parametrize(
    ("raw", "minimum", "maximum", "expected"),
    [
        ("floor(Uniform(1, 100))", 1, 100, True),
        ("Min(Poisson(3), 50)", 1, 100, False),
        ("Uniform(50, 200)", 1, 100, False),
        ("Min(Poisson(3), 100)", None, 100, True),
        ("Piecewise((Poisson(2), Uniform(0, 1) < 0.5), (Poisson(9), True))", 0, None, False),
    ],
)
def test_is_within(raw: str, minimum: float | None, maximum: float | None, expected: bool) -> None:
    assert Expression(raw).is_within(minimum, maximum) is expected


# An Expression that may take t in a distribution's parameters, as request_interval does.
def _over_time(raw: str, minimum: float | None = None, duration: float | None = None) -> Expression:
    return Expression(raw, minimum=minimum, duration=duration, time_in_parameters=True)


# t inside a distribution's parameters is opt-in and then counts as t: "Exponential(5 + t/10)" varies with time
# and lists t among its symbols, "Exponential(5)" does not. Without the opt-in the parameter must be a constant,
# and a parameter may read t only, not another draw.
def test_time_in_a_distribution_parameter_is_seen() -> None:
    assert _over_time("Exponential(5 + t/10)").varies_with_time
    assert _over_time("Exponential(5 + t/10)").free_symbols == {"t"}
    assert not _over_time("Exponential(5)").varies_with_time
    assert _over_time("t + Exponential(5)").varies_with_time
    with pytest.raises(ValueError, match="rate must be a finite constant, got t/10 \\+ 5"):
        Expression("Exponential(5 + t/10)")
    with pytest.raises(ValueError, match="disallowed symbol"):
        Expression("Normal(t, 1)", allow_time=False, time_in_parameters=True)
    with pytest.raises(ValueError, match="mean must be a constant or an expression of t"):
        _over_time("Normal(Uniform(0, 1) + t, 1)")
    with pytest.raises(ValueError, match="requires std > 0, got std = 0"):
        _over_time("Normal(512, 0)")


# A draw uses the parameters as they stand at the given t: 2000 seeded draws of "Exponential(10 + t)"
# average 0.1 at t=0 and 0.01 at t=90 (within 10%), which is also what mean(t) gives. Drawing without a t is an error.
def test_draw_uses_the_parameters_at_t() -> None:
    expression = _over_time("Exponential(10 + t)")
    assert expression.mean(0.0) == pytest.approx(0.1) and expression.mean(90.0) == pytest.approx(0.01)
    for t, mean in ((0.0, 0.1), (90.0, 0.01)):
        draws = np.asarray(expression.sample(t, rng=np.random.default_rng(0), size=2000))
        assert float(draws.mean()) == pytest.approx(mean, rel=0.1)
    with pytest.raises(ValueError, match="requires \\['t'\\]"):
        expression.sample(rng=np.random.default_rng(0))


# A support that moves with t is bounded over the window: "Uniform(t, t + 1)" over 60s lies in [0, 61],
# and "0.05 + Exponential(20 + t)" is at least 0.05.
def test_bounds_of_a_support_that_moves_with_time() -> None:
    assert _over_time("Uniform(t, t + 1)", duration=60).bounds == (0.0, 61.0)
    assert _over_time("0.05 + Exponential(20 + t)", duration=60).bounds == (0.05, float("inf"))


# Random expressions over t that can be drawn from at every t in a 60s window pass the check, and so
# do expressions the check does not apply to. A LogNormal passes with or without t, since its mean comes
# from the table, and a gap with t and no distribution passes although its bounds are undecidable.
@pytest.mark.parametrize(
    "raw",
    [
        "Exponential(5 + t/10)",
        "Exponential(0.1 + t)",
        "Gamma(2, 0.1 + t)",
        "Uniform(t, t + 1)",
        "0.05 + Exponential(20 + t)",
        "Max(0, Normal(1 + t, 0.1))",
        "Exponential(10)",
        "LogNormal(-2.55, 0.7)",
        "LogNormal(-2.55 + t/100, 0.7)",
        "Pareto(1 + t, 2)",
        "DiscreteUniform([0.1, 0.2]) + t/100",
        "1/t",
        "Piecewise((oo, t < 5), (0.1, True))",
    ],
)
def test_valid_draws_over_time_are_accepted(raw: str) -> None:
    _over_time(raw, minimum=0, duration=60).require_valid_draws()


# Over a 60s window each of these is rejected, naming the condition and a t where one is found: a rate of 0 at
# t=0, a rate that reaches 0 at t=10, a rate with a pole at t=5 that cannot be shown finite, a rate that is
# infinite at t=0, a distribution with no row, a Pareto with no finite mean, and a gap that cannot be shown to
# stay at or above 0.
@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("Exponential(t)", "Exponential\\(rate\\) requires 'rate > 0', which fails at t = 0 over \\[0, 60\\]"),
        ("Exponential(10 - t)", "Exponential\\(rate\\) requires 'rate > 0', which fails at t = 10 over \\[0, 60\\]"),
        ("Exponential(1/(t - 5))", "requires 'rate is a finite real', which could not be proved over \\[0, 60\\]"),
        ("Exponential(1/t)", "requires 'rate is a finite real', which fails at t = 0 over \\[0, 60\\]"),
        ("Abs(Cauchy(1 + t, 1))", "Distribution 'Cauchy' is not supported"),
        ("Pareto(1 + t, 1)", "requires 'alpha > 1 for a finite mean', which fails at t = 0 over \\[0, 60\\]"),
        ("Exponential(5 + t) - 0.01", "cannot be shown to stay inside the permitted range"),
    ],
)
def test_invalid_draws_over_time_are_rejected(raw: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _over_time(raw, minimum=0, duration=60).require_valid_draws()


# The check needs a window: a random expression over t built with no duration is refused.
def test_valid_draws_need_a_duration() -> None:
    with pytest.raises(ValueError, match="needs a duration"):
        _over_time("Exponential(5 + t)", minimum=0).require_valid_draws()


# With t allowed in parameters, a parameter that cannot follow a curve is still refused when parsed, by name:
# a gamma's shape, and any parameter of Beta, Poisson, Binomial or Geometric.
@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("Gamma(2 + t, 0.1)", "shape of Gamma\\(shape, scale\\) cannot vary with t. Only scale can."),
        ("Beta(2 + t, 5)", "the parameters of Beta\\(alpha, beta\\) cannot vary with t"),
        ("Poisson(3 + t)", "the parameters of Poisson\\(mean\\) cannot vary with t"),
        ("Binomial(10, 1/(2 + t))", "the parameters of Binomial\\(n, p\\) cannot vary with t"),
        ("Geometric(1/(2 + t))", "the parameters of Geometric\\(p\\) cannot vary with t"),
    ],
)
def test_parameters_that_cannot_follow_a_curve_are_rejected(raw: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _over_time(raw)


# sample_base and value_given split a draw from the time it is read at. For "0.05 + Exponential(20 + t)" the
# base is one Exponential(1) draw per value, and a row z reads as 0.05 + z/20 at t=0 and 0.05 + z/80 at t=60.
# For "Poisson(3)/(10 + t)" the base is the Poisson draw itself. A value with no draw has no columns.
def test_a_draw_is_read_at_any_time() -> None:
    moving = _over_time("0.05 + Exponential(20 + t)")
    base = moving.sample_base(np.random.default_rng(0), 4)
    np.testing.assert_array_equal(base[:, 0], np.random.default_rng(0).standard_exponential(4))
    z = float(base[0, 0])
    assert moving.value_given([z], 0.0) == pytest.approx(0.05 + z / 20)
    assert moving.value_given([z], 60.0) == pytest.approx(0.05 + z / 80)
    still = _over_time("Poisson(3)/(10 + t)")
    draws = still.sample_base(np.random.default_rng(1), 4)
    np.testing.assert_array_equal(draws[:, 0], np.random.default_rng(1).poisson(3, 4))
    assert still.value_given([6.0], 2.0) == pytest.approx(0.5)
    assert Expression("1/(1 + t)").sample_base(np.random.default_rng(0), 3).shape == (3, 0)
    assert Expression("1/(1 + t)").value_given([], 1.0) == pytest.approx(0.5)
    # division by zero reads as an infinite value
    assert Expression("1/t").value_given([], 0.0) == math.inf


# Weibull with a time-varying shape proves its finite mean via gamma interval bounds over [0, 10].
def test_weibull_with_time_varying_shape_passes_require_valid_draws() -> None:
    _over_time("Weibull(0.1, 2 + t/10)", minimum=0, duration=10).require_valid_draws()


# require_valid_draws also validates time-free random expressions: finite mean (rejecting
# Pareto(1, 1)), provable range bounds (rejecting 0.5 + Normal(0.5, 0.1), an unprovable
# Piecewise with a draw, and an upper-bound violation).
@pytest.mark.parametrize(
    ("raw", "minimum", "maximum", "match"),
    [
        ("Pareto(1, 1)", 0, None, "finite mean"),
        ("0.5 + Normal(0.5, 0.1)", 0, None, "permitted range"),
        ("Piecewise((Exponential(1), t < 5), (0.1, True))", 0, None, "permitted range"),
        ("Uniform(1, 5)", 0, 3, "permitted range"),
    ],
)
def test_require_valid_draws_checks_time_free_and_bounds(
    raw: str, minimum: float | None, maximum: float | None, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        Expression(raw, minimum=minimum, maximum=maximum, duration=10, time_in_parameters=True).require_valid_draws()


# Expression.sample rejects NaN draws (such as 0/0 from Poisson/Poisson) instead of letting
# NaN slip past (samples < lo) | (samples > hi).
def test_sample_rejects_nan_draws() -> None:
    expr = Expression("Poisson(0.5)/Poisson(0.5)", minimum=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        with pytest.raises(ValueError, match="drew nan"):
            expr.sample(rng=np.random.default_rng(0), size=200)


# Expression.mean(t) substitutes t outside random variables before checking linearity: a Piecewise
# that mixes a time-varying Exponential branch with a constant branch evaluates cleanly at both times.
def test_mean_substitutes_t_outside_random_variables() -> None:
    expr = _over_time("Piecewise((Exponential(5 + t), t < 5), (0.1, True))")
    assert expr.mean(t=2.0) == pytest.approx(1.0 / 7.0)
    assert expr.mean(t=6.0) == pytest.approx(0.1)


# _interval bounds sympy.gamma on [0, hi], [lo, oo), and returns None when the lower bound is negative.
def test_gamma_interval_bounds_edge_cases() -> None:
    zero_wide = _interval(sympy.gamma(_T), 5.0)
    assert zero_wide is not None
    assert float(zero_wide[0]) == pytest.approx(0.8856031944, abs=1e-6)
    assert zero_wide[1] == sympy.oo

    zero_narrow = _interval(sympy.gamma(_T), 1.0)
    assert zero_narrow is not None
    assert float(zero_narrow[0]) == pytest.approx(1.0)
    assert zero_narrow[1] == sympy.oo

    inf_from_one = _interval(sympy.gamma(1 + _T), None)
    assert inf_from_one is not None
    assert float(inf_from_one[0]) == pytest.approx(0.8856031944, abs=1e-6)
    assert inf_from_one[1] == sympy.oo

    inf_from_two = _interval(sympy.gamma(2 + _T), None)
    assert inf_from_two is not None
    assert float(inf_from_two[0]) == pytest.approx(1.0)
    assert inf_from_two[1] == sympy.oo

    assert _interval(sympy.gamma(-1 + _T), 5.0) is None


# require_valid_draws accepts a time-free random expression when duration is omitted, and sample()
# rejects deterministic non-real values (sqrt(-1)) and NaN values (sin(t)/t at t=0) under bounds.
def test_require_valid_draws_without_duration_and_nonreal_or_nan_sample() -> None:
    Expression("Exponential(10)", minimum=0).require_valid_draws()
    with pytest.raises(ValueError, match="is not real"):
        Expression("sqrt(-1)").sample()
    with pytest.raises(ValueError, match="outside the permitted range"):
        Expression("sin(t)/t", minimum=0).sample(t=0.0)


# require_valid_draws rejects expressions that can divide exact 0 by exact 0 (such as
# Poisson(0.5)/Poisson(0.5), Poisson(0.5)/t, or Max(0, Normal(0, 1))/DiscreteUniform([0, 1])) while
# allowing continuous numerators over t (Exponential(5)/t) and strictly positive denominators.
def test_require_valid_draws_rejects_indeterminate_zero_division() -> None:
    with pytest.raises(ValueError, match="0/0"):
        Expression("Poisson(0.5)/Poisson(0.5)", minimum=0, duration=10).require_valid_draws()
    with pytest.raises(ValueError, match="0/0"):
        Expression("Poisson(0.5)/t", minimum=0, duration=10).require_valid_draws()
    with pytest.raises(ValueError, match="0/0"):
        Expression("Max(0, Normal(0, 1))/DiscreteUniform([0, 1])", minimum=0, duration=10).require_valid_draws()
    Expression("Exponential(5)/t", minimum=0, duration=10, time_in_parameters=True).require_valid_draws()
    Expression("Poisson(3)/(10 + t)", minimum=0, duration=10, time_in_parameters=True).require_valid_draws()
    Expression("Geometric(0.5)/t", minimum=0, duration=10, time_in_parameters=True).require_valid_draws()
