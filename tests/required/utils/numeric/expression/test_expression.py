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
import numpy as np
import pytest

from inference_perf.utils.numeric.expression import DistributionSummary, Expression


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


# describe() summarizes constants, linear combinations, and single random variables under rounding and
# constant clamping, recovering the inner distribution shape, mean, std_dev (for Normal), and proven bounds.
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("256", DistributionSummary(name=None, mean=256.0, std_dev=None, bounds=(256.0, 256.0), is_constant=True)),
        (
            "floor(Min(Max(Normal(512, 64), 128), 1024) + 1/2)",
            DistributionSummary(name="Normal", mean=512.0, std_dev=64.0, bounds=(128.0, 1024.0), is_constant=False),
        ),
        (
            "Max(floor(Normal(128, 16)), 1)",
            DistributionSummary(name="Normal", mean=128.0, std_dev=16.0, bounds=(1.0, float("inf")), is_constant=False),
        ),
        (
            "2 * floor(Normal(50, 5) + 1/2) + 10",
            DistributionSummary(
                name="Normal", mean=110.0, std_dev=10.0, bounds=(float("-inf"), float("inf")), is_constant=False
            ),
        ),
        (
            "floor(Uniform(100, 300) + 1/2)",
            DistributionSummary(name="Uniform", mean=200.0, std_dev=None, bounds=(100.0, 300.0), is_constant=False),
        ),
        (
            "floor(Min(Uniform(2, 7), 6) + 1/2)",
            DistributionSummary(name="Uniform", mean=4.0, std_dev=None, bounds=(2.0, 6.0), is_constant=False),
        ),
        (
            "Poisson(32) + Poisson(64)",
            DistributionSummary(name=None, mean=96.0, std_dev=None, bounds=(0.0, float("inf")), is_constant=False),
        ),
    ],
)
def test_describe_summarizes_constants_linear_and_wrapped_single_rv(raw: str, expected: DistributionSummary) -> None:
    assert Expression(raw, allow_time=False).describe() == expected


# describe() preserves an integer shift folded with + 1/2 by SymPy inside floor():
# floor(50 + LogNormal(0, 1) + 1/2) parses as floor(rv + 101/2), whose nominal mean is 50 + exp(0.5).
def test_describe_preserves_integer_shift_inside_half_rounded_floor() -> None:
    summary = Expression("floor(50 + LogNormal(0, 1) + 1/2)", allow_time=False).describe()
    assert summary is not None
    assert summary.name == "LogNormal"
    assert summary.std_dev is None
    assert summary.bounds == (50.0, float("inf"))
    assert summary.mean == pytest.approx(50.0 + float(np.exp(0.5)))


# describe() returns None when an expression varies with t, combines multiple RVs under rounding or clamping,
# multiplies draws, uses Piecewise, heavily censors a Uniform, clamps past the nominal mean, or has an infinite mean.
@pytest.mark.parametrize(
    "raw",
    [
        "10 + 2*t",
        "Poisson(4) * Poisson(4)",
        "Piecewise((100, Uniform(0, 1) < 0.5), (500, True))",
        "floor(Normal(10, 2) + Normal(20, 2))",
        "Min(Normal(10, 2), Normal(20, 2))",
        "floor(Min(Uniform(10, 50), 20) + 1/2)",
        "floor(Max(Uniform(10, 50), 30) + 1/2)",
        "floor(Min(Max(Normal(512, 64), 10), 50) + 1/2)",
        "Pareto(1, 1)",
        "floor(Min(Pareto(1, 1), 100))",
    ],
)
def test_describe_returns_none_for_unsummarizable_expressions(raw: str) -> None:
    assert Expression(raw).describe() is None
