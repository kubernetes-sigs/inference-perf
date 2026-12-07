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

from inference_perf.config import Distribution, DistributionType
from inference_perf.utils.numeric.distribution import (
    compile_legacy_distribution,
    distribution_to_expression,
    generate_distribution,
    sample_from_distribution,
    sample_lengths,
    sample_values,
    value_bounds,
    value_ceiling,
)
from inference_perf.utils.numeric.distribution import utils as dist_utils


class TestSampleFromDistribution:
    def test_normal_within_bounds(self) -> None:
        config = Distribution(type=DistributionType.NORMAL, mean=500.0, min=100, max=900, std_dev=100.0)
        result = sample_from_distribution(config, 1000, rng=np.random.default_rng(42))
        assert result.min() >= 100
        assert result.max() <= 900
        assert len(result) == 1000

    def test_normal_approximate_mean(self) -> None:
        config = Distribution(type=DistributionType.NORMAL, mean=200.0, min=10, max=2000, std_dev=50.0)
        result = sample_from_distribution(config, 10000, rng=np.random.default_rng(42))
        assert abs(result.mean() - 200.0) < 5.0

    def test_skew_normal_within_bounds(self) -> None:
        config = Distribution(type=DistributionType.SKEW_NORMAL, mean=200.0, min=10, max=2000, std_dev=80.0, skew=2.5)
        result = sample_from_distribution(config, 1000, rng=np.random.default_rng(42))
        assert result.min() >= 10
        assert result.max() <= 2000

    def test_skew_normal_positive_skew_has_right_tail(self) -> None:
        config = Distribution(type=DistributionType.SKEW_NORMAL, mean=100.0, min=0, max=1000, std_dev=50.0, skew=5.0)
        result = sample_from_distribution(config, 10000, rng=np.random.default_rng(42))
        # With positive skew, the median should be less than the mean of the samples
        median = float(np.median(result))
        mean = float(result.mean())
        assert median <= mean

    def test_skew_normal_zero_skew_approximates_normal(self) -> None:
        config_skew = Distribution(type=DistributionType.SKEW_NORMAL, mean=500.0, min=0, max=1000, std_dev=100.0, skew=0.0)
        config_normal = Distribution(type=DistributionType.NORMAL, mean=500.0, min=0, max=1000, std_dev=100.0)
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        result_skew = sample_from_distribution(config_skew, 10000, rng=rng1)
        result_normal = sample_from_distribution(config_normal, 10000, rng=rng2)
        # Means should be close (both target 500)
        assert abs(float(result_skew.mean()) - float(result_normal.mean())) < 20.0

    def test_lognormal_within_bounds(self) -> None:
        config = Distribution(type=DistributionType.LOGNORMAL, mean=150.0, min=1, max=4096, std_dev=60.0)
        result = sample_from_distribution(config, 1000, rng=np.random.default_rng(42))
        assert result.min() >= 1
        assert result.max() <= 4096

    def test_lognormal_zero_std_dev_constant(self) -> None:
        config = Distribution(type=DistributionType.LOGNORMAL, mean=100.0, min=1, max=500, std_dev=0.0)
        result = sample_from_distribution(config, 100, rng=np.random.default_rng(42))
        assert all(v == 100 for v in result)

    def test_lognormal_negative_mean_raises(self) -> None:
        config = Distribution(type=DistributionType.LOGNORMAL, mean=-5.0, min=-10, max=100, std_dev=10.0)
        with pytest.raises(ValueError, match="mean > 0"):
            sample_from_distribution(config, 100)

    def test_uniform_within_bounds(self) -> None:
        config = Distribution(type=DistributionType.UNIFORM, mean=50.0, min=10, max=100)
        result = sample_from_distribution(config, 1000, rng=np.random.default_rng(42))
        assert result.min() >= 10
        assert result.max() <= 100

    def test_uniform_covers_range(self) -> None:
        config = Distribution(type=DistributionType.UNIFORM, mean=50.0, min=1, max=10)
        result = sample_from_distribution(config, 10000, rng=np.random.default_rng(42))
        unique_vals = set(result.tolist())
        # Should cover most of the [1, 10] range
        assert len(unique_vals) >= 9

    def test_poisson_within_bounds(self) -> None:
        config = Distribution(type=DistributionType.POISSON, mean=4.2, min=0, max=50)
        result = sample_from_distribution(config, 1000, rng=np.random.default_rng(42))
        assert result.min() >= 0
        assert result.max() <= 50

    def test_poisson_approximate_mean(self) -> None:
        config = Distribution(type=DistributionType.POISSON, mean=10.0, min=0, max=100)
        result = sample_from_distribution(config, 10000, rng=np.random.default_rng(42))
        assert abs(float(result.mean()) - 10.0) < 1.0

    def test_deterministic_seeding(self) -> None:
        config = Distribution(type=DistributionType.NORMAL, mean=500.0, min=100, max=900, std_dev=100.0)
        result1 = sample_from_distribution(config, 100, rng=np.random.default_rng(42))
        result2 = sample_from_distribution(config, 100, rng=np.random.default_rng(42))
        np.testing.assert_array_equal(result1, result2)

    def test_different_seeds_differ(self) -> None:
        config = Distribution(type=DistributionType.NORMAL, mean=500.0, min=100, max=900, std_dev=100.0)
        result1 = sample_from_distribution(config, 100, rng=np.random.default_rng(42))
        result2 = sample_from_distribution(config, 100, rng=np.random.default_rng(99))
        assert not np.array_equal(result1, result2)

    def test_fixed_value_std_dev_zero(self) -> None:
        config = Distribution(type=DistributionType.NORMAL, mean=50.0, min=50, max=50, std_dev=0.0)
        result = sample_from_distribution(config, 100, rng=np.random.default_rng(42))
        assert all(v == 50 for v in result)

    def test_invalid_count_zero(self) -> None:
        config = Distribution(type=DistributionType.NORMAL, mean=50.0, min=10, max=100, std_dev=10.0)
        with pytest.raises(ValueError, match="positive"):
            sample_from_distribution(config, 0)

    def test_invalid_min_greater_than_max(self) -> None:
        # Pydantic validator catches this at construction time
        with pytest.raises(Exception, match="min.*max"):
            Distribution(type=DistributionType.NORMAL, mean=50.0, min=100, max=10, std_dev=10.0)


class TestLegacyGenerateDistribution:
    """Ensure the original generate_distribution function still works unchanged."""

    def test_output_shape_and_bounds(self) -> None:
        result = generate_distribution(min=10, max=100, mean=50, std_dev=20, total_count=500)
        assert len(result) == 500
        assert result.min() >= 10
        assert result.max() <= 100

    def test_fixed_value(self) -> None:
        result = generate_distribution(min=42, max=42, mean=42, std_dev=0, total_count=100)
        assert all(v == 42 for v in result)


# sample_values in fractional mode keeps fractions. Inputs: the number 0.25 and the expression 'Uniform(0.1, 0.4)'.
# Expected: 0.25 repeated, and draws strictly inside (0.1, 0.4) with a fractional part.
def test_sample_values_fractional() -> None:
    rng = np.random.default_rng(0)
    assert np.all(sample_values(0.25, 3, rng, integer=False) == 0.25)
    draws = sample_values("Uniform(0.1, 0.4)", 100, rng, integer=False)
    assert np.all((draws > 0.1) & (draws < 0.4)) and np.any(draws != np.round(draws))


# sample_values in integer mode matches sample_lengths draw for draw: same seed, same expression or number.
def test_sample_values_integer_matches_sample_lengths() -> None:
    for value in ("floor(Min(Max(Normal(100, 20), 10), 200) + 1/2)", "floor(Normal(100, 20))", 7):
        a = sample_values(value, 50, np.random.default_rng(3), integer=True)
        b = sample_lengths(value, 50, np.random.default_rng(3))
        assert a.tolist() == b.tolist()


# value_ceiling: the worst case each form can produce. Inputs and expected ceilings: the int 99 -> 99;
# 'Min(Max(Normal(512, 10), 10), 1024)' -> 1024; 'Min(LogNormal(6, 0.5), 4096)' -> 4096; 'Normal(50, 10)' -> inf
# (unbounded); 'Piecewise((1, Normal(0, 1) > 0), (2, True))' -> None (no interval rule, nothing proven).
def test_value_ceiling() -> None:
    assert value_ceiling(99) == 99.0
    assert value_ceiling("Min(Max(Normal(512, 10), 10), 1024)") == 1024.0
    assert value_ceiling("Min(LogNormal(6, 0.5), 4096)") == 4096.0
    assert value_ceiling("Normal(50, 10)") == float("inf")
    assert value_ceiling("Piecewise((1, Normal(0, 1) > 0), (2, True))") is None


# sample_values enforces the whole-number rule too, for callers that skip config validation. Input:
# 'Normal(100, 20)' in integer mode. Expected: ValueError. The same string in fractional mode samples.
def test_sample_values_integer_rejects_continuous_expression() -> None:
    with pytest.raises(ValueError, match="not whole numbers"):
        sample_values("Normal(100, 20)", 5, np.random.default_rng(0), integer=True)
    assert len(sample_values("Normal(100, 20)", 5, np.random.default_rng(0), integer=False)) == 5


# Repeated single-value draws reuse the compiled Expression from the lru_cache instead of re-parsing SymPy
# per call, while still producing independent draws when driven by a shared or distinct numpy Generator.
def test_compiled_expression_cache_reuses_expression_across_draws() -> None:
    dist_utils._compile_expression.cache_clear()
    dist_utils._is_integer_valued.cache_clear()
    dist_utils._distribution_key_to_expression.cache_clear()

    rng = np.random.default_rng(7)
    draws = [int(sample_values("1 + Poisson(5)", 1, rng, integer=True)[0]) for _ in range(25)]
    assert len(set(draws)) > 1
    assert dist_utils._compile_expression.cache_info().misses == 1
    assert dist_utils._compile_expression.cache_info().hits >= 24
    assert dist_utils._is_integer_valued.cache_info().misses == 1
    assert dist_utils._is_integer_valued.cache_info().hits == 24

    dist = Distribution(type=DistributionType.NORMAL, mean=100.0, std_dev=15.0, min=10, max=200)
    dist_draws = [int(sample_from_distribution(dist, 1, rng)[0]) for _ in range(20)]
    assert len(set(dist_draws)) > 1
    assert dist_utils._distribution_key_to_expression.cache_info().misses == 1
    assert dist_utils._distribution_key_to_expression.cache_info().hits == 19
    assert dist_utils._compile_expression.cache_info().misses == 2


# A degenerate uniform Distribution (min == max) in fractional mode compiles to a constant instead of an
# invalid Uniform(x, x) expression, and a fixed Distribution preserves its fractional mean when integer=False.
def test_degenerate_uniform_and_fixed_fractional_compile_cleanly() -> None:
    point_uniform = Distribution(type=DistributionType.UNIFORM, min=1, max=1, mean=1.0, std_dev=0.0)
    assert distribution_to_expression(point_uniform, integer=False) == "1"
    assert compile_legacy_distribution(point_uniform, integer=False) == 1.0
    draws = sample_from_distribution(point_uniform, 5, np.random.default_rng(0), integer=False)
    np.testing.assert_array_equal(draws, np.full(5, 1.0))

    fixed = Distribution(type=DistributionType.FIXED, mean=0.5, min=0, max=1)
    assert distribution_to_expression(fixed, integer=False) == "0.5"
    assert distribution_to_expression(fixed, integer=True) == "0"
    assert compile_legacy_distribution(fixed, integer=False) == 0.5
    assert compile_legacy_distribution(fixed, integer=True) == 0


# compile_legacy_distribution covers Poisson without floor, dropping redundant Min/Max wrappers,
# io lognormal min-shift and degenerate uniform, variance folding, std_dev=0 collapse, and io normal rejection.
def test_compile_legacy_distribution_branches() -> None:
    # Poisson is already whole-numbered and non-negative, so min=0 needs no Max or floor wrapper.
    assert (
        compile_legacy_distribution(Distribution(type=DistributionType.POISSON, min=0, max=10, mean=3))
        == "Min(Poisson(3), 10)"
    )
    # Uniform on io=True with min == max collapses to the integer constant.
    assert compile_legacy_distribution(Distribution(type=DistributionType.UNIFORM, min=16, max=16), io=True) == 16
    # Variance folds into std_dev during Distribution validation (variance=100 -> std_dev=10).
    assert (
        compile_legacy_distribution(
            Distribution(type=DistributionType.NORMAL, min=10, max=100, mean=50, std_dev=0, variance=100)
        )
        == "floor(Min(Max(Normal(50, 10), 10), 100) + 1/2)"
    )
    # std_dev=0 collapses to clamped constant.
    assert compile_legacy_distribution(Distribution(type=DistributionType.NORMAL, min=10, max=100, mean=50, std_dev=0)) == 50
    # io=True lognormal shifts by min.
    compiled_ln = compile_legacy_distribution(
        Distribution(type=DistributionType.LOGNORMAL, min=10, max=500, mean=100, std_dev=20), io=True
    )
    assert isinstance(compiled_ln, str) and "10 + LogNormal(" in compiled_ln
    # io=True normal with mean outside [min, max] raises ValueError.
    with pytest.raises(ValueError, match="Mean cannot be outside"):
        compile_legacy_distribution(Distribution(type=DistributionType.NORMAL, min=10, max=100, mean=512, std_dev=50), io=True)


# value_bounds returns exact (low, high) for numbers, bounded expressions, half-bounded expressions, and Piecewise.
def test_value_bounds_forms() -> None:
    assert value_bounds(42) == (42.0, 42.0)
    assert value_bounds("floor(Uniform(10, 100))") == (10.0, 100.0)
    assert value_bounds("Poisson(3)") == (0.0, float("inf"))
    assert value_bounds("Piecewise((1, Normal(0, 1) > 0), (2, True))") == (float("-inf"), float("inf"))


# Tiny std_dev / mean ratios stay accurate via log1p (instead of rounding log(1 + x) to 0.0), and ratios
# that underflow (std_dev / mean)**2 to 0 in float64 fall back to a constant expression instead of invalid LogNormal(..., 0.0).
def test_lognormal_tiny_std_dev_ratio_falls_back_to_constant() -> None:
    mild = Distribution(type=DistributionType.LOGNORMAL, mean=1e6, std_dev=1e-4, min=1, max=2_000_000)
    mild_draws = sample_from_distribution(mild, 4, np.random.default_rng(0))
    np.testing.assert_array_equal(mild_draws, np.full(4, 1_000_000))

    extreme = Distribution(type=DistributionType.LOGNORMAL, mean=1e6, std_dev=1e-160, min=1, max=2_000_000)
    assert distribution_to_expression(extreme) == "1000000"
    draws = sample_from_distribution(extreme, 4, np.random.default_rng(0))
    np.testing.assert_array_equal(draws, np.full(4, 1_000_000))
    io_draws = generate_distribution(
        min=1, max=2_000_000, mean=1e6, std_dev=1e-160, total_count=4, dist_type="lognormal", rng=np.random.default_rng(0)
    )
    np.testing.assert_array_equal(io_draws, np.full(4, 1_000_000))


# Expressions that overflow float64 to inf at sample time raise ValueError instead of returning inf
# or silently wrapping to negative int64 inside sample_lengths, even when only some draws overflow.
def test_non_finite_expression_samples_rejected() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        sample_values("exp(1000)", 4, np.random.default_rng(0), integer=False)
    # Mixed finite (0.0) and non-finite (inf) batch in one call catches any-vs-all mistakes.
    with pytest.raises(ValueError, match="non-finite"):
        sample_values("exp(Normal(0, 1000))", 50, np.random.default_rng(0), integer=False)
    with pytest.raises(ValueError, match="non-finite"):
        sample_lengths("Max(floor(LogNormal(1000, 10)), 1)", 10, np.random.default_rng(0))


# Finite float64 whole-number expressions outside signed 64-bit integer range (+/- 2**63) raise
# ValueError in sample_lengths (including mixed in-range/overflow batches), while 2**63 - 1024 passes.
def test_sample_lengths_rejects_int64_overflow_and_accepts_in_range() -> None:
    with pytest.raises(ValueError, match="64-bit integer range"):
        sample_lengths("2**63", 2, np.random.default_rng(0))
    with pytest.raises(ValueError, match="64-bit integer range"):
        sample_lengths("-2**63", 2, np.random.default_rng(0))
    with pytest.raises(ValueError, match="64-bit integer range"):
        sample_lengths("10**19 * Binomial(1, 1/2)", 20, np.random.default_rng(0))
    max_safe = sample_lengths("2**63 - 1024", 2, np.random.default_rng(0))
    np.testing.assert_array_equal(max_safe, np.full(2, (1 << 63) - 1024, dtype=np.int_))


# compile_legacy_distribution enforces mean < min on IO normal blocks, falls back for non-IO types
# (poisson, skew_normal) when io=True, clamps and rounds degenerate std_dev=0 non-fixed blocks, and
# collapses point non-IO uniforms (min == max) to a bare integer.
def test_compile_legacy_distribution_edge_cases() -> None:
    with pytest.raises(ValueError, match="Mean cannot be outside"):
        compile_legacy_distribution(
            Distribution(type=DistributionType.NORMAL, min=10, max=100, mean=5, std_dev=5),
            integer=True,
            io=True,
        )

    assert (
        compile_legacy_distribution(Distribution(type=DistributionType.POISSON, min=1, max=20, mean=5), integer=True, io=True)
        == "Min(Max(Poisson(5), 1), 20)"
    )
    skew_expr = compile_legacy_distribution(
        Distribution(type=DistributionType.SKEW_NORMAL, min=10, max=200, mean=50, std_dev=10, skew=2.0),
        integer=True,
        io=True,
    )
    assert isinstance(skew_expr, str) and "Abs(Normal(0, 1))" in skew_expr

    # Non-fixed zero-spread blocks round fractional means (unlike FIXED which truncates) and clamp to [min, max].
    assert (
        compile_legacy_distribution(
            Distribution(type=DistributionType.NORMAL, min=1, max=100, mean=50.7, std_dev=0),
            integer=True,
            io=False,
        )
        == 51
    )
    assert (
        compile_legacy_distribution(
            Distribution(type=DistributionType.NORMAL, min=0, max=10, mean=0.8, std_dev=0),
            integer=True,
            io=False,
        )
        == 1
    )
    assert (
        compile_legacy_distribution(
            Distribution(type=DistributionType.NORMAL, min=10, max=100, mean=5, std_dev=0),
            integer=True,
            io=False,
        )
        == 10
    )
    assert (
        compile_legacy_distribution(
            Distribution(type=DistributionType.NORMAL, min=10, max=100, mean=150, std_dev=0),
            integer=True,
            io=False,
        )
        == 100
    )
    assert (
        compile_legacy_distribution(
            Distribution(type=DistributionType.UNIFORM, min=3, max=3),
            integer=True,
            io=False,
        )
        == 3
    )
