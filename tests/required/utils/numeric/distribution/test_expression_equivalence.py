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
"""Every Distribution config has a corresponding Expression.

``distribution_to_expression`` is the compiler the Distribution samplers now
run on. These tests prove the mapping is total (every DistributionType member
compiles to a string Expression accepts) and that each compiled expression
draws from the distribution the legacy numpy sampler drew from, checked
against closed-form moments. Same-seed draws match the legacy sampler
statistically, not bit-for-bit: the draw streams changed when sampling moved
to Expression.
"""

from math import log, pi, sqrt

import numpy as np
from numpy.typing import NDArray
import pytest

from inference_perf.config import Distribution, DistributionType
from inference_perf.utils.numeric.distribution import (
    compile_legacy_distribution,
    distribution_to_expression,
    generate_distribution,
    sample_from_distribution,
    sample_lengths,
    sample_values,
)
from inference_perf.utils.numeric.expression import Expression


# One representative config per DistributionType, parameterised so each type's
# distinguishing parameter matters (skew for skew_normal, mean-as-lambda for
# poisson, ...). Bounds are wide so moment checks below see the distribution,
# not the clip tail.
_CONFIGS = {
    DistributionType.NORMAL: Distribution(type=DistributionType.NORMAL, mean=500.0, min=0, max=10000, std_dev=100.0),
    DistributionType.SKEW_NORMAL: Distribution(
        type=DistributionType.SKEW_NORMAL, mean=500.0, min=-10000, max=10000, std_dev=100.0, skew=4.0
    ),
    DistributionType.LOGNORMAL: Distribution(type=DistributionType.LOGNORMAL, mean=150.0, min=0, max=100000, std_dev=60.0),
    DistributionType.UNIFORM: Distribution(type=DistributionType.UNIFORM, mean=0.0, min=10, max=100),
    DistributionType.POISSON: Distribution(type=DistributionType.POISSON, mean=10.0, min=0, max=1000),
    DistributionType.FIXED: Distribution(type=DistributionType.FIXED, mean=99.9, min=0, max=1000),
}


class TestEveryDistributionTypeCompiles:
    # The compiler must cover the whole enum: adding a DistributionType member
    # without a mapping fails here, not at first use.
    def test_config_table_covers_every_type(self) -> None:
        assert set(_CONFIGS) == set(DistributionType)

    # Each type's config compiles to a string that Expression parses with
    # randomness allowed and time disallowed (a length can never depend on t).
    @pytest.mark.parametrize("dist_type", list(DistributionType), ids=lambda d: d.value)
    def test_compiles_to_valid_expression(self, dist_type: DistributionType) -> None:
        raw = distribution_to_expression(_CONFIGS[dist_type])
        expression = Expression(raw, allow_time=False)
        assert expression.free_symbols == set()

    # Sampling through the public API works for every type: 100 draws from
    # each config come back as 100 integers.
    @pytest.mark.parametrize("dist_type", list(DistributionType), ids=lambda d: d.value)
    def test_samples_through_public_api(self, dist_type: DistributionType) -> None:
        result = sample_from_distribution(_CONFIGS[dist_type], 100, rng=np.random.default_rng(0))
        assert len(result) == 100
        assert np.issubdtype(result.dtype, np.integer)

    # Same seed, same array, for every type: the compiled expressions stay
    # reproducible under a seeded Generator (the old functional prototype lost
    # this for skew_normal).
    @pytest.mark.parametrize("dist_type", list(DistributionType), ids=lambda d: d.value)
    def test_reproducible_with_same_seed(self, dist_type: DistributionType) -> None:
        a = sample_from_distribution(_CONFIGS[dist_type], 200, rng=np.random.default_rng(11))
        b = sample_from_distribution(_CONFIGS[dist_type], 200, rng=np.random.default_rng(11))
        np.testing.assert_array_equal(a, b)


class TestCompiledMomentsMatchLegacySampler:
    # Normal(500, 100): 20000 draws should have mean ~500 and std ~100.
    def test_normal(self) -> None:
        result = sample_from_distribution(_CONFIGS[DistributionType.NORMAL], 20000, rng=np.random.default_rng(1))
        assert abs(float(result.mean()) - 500.0) < 3.0
        assert abs(float(result.std()) - 100.0) < 3.0

    # Azzalini skew-normal with location 500, scale 100, shape a=4:
    # delta = a/sqrt(1+a^2), E[X] = loc + scale*delta*sqrt(2/pi) ~ 577.4 and
    # Var[X] = scale^2*(1 - 2*delta^2/pi) ~ 100^2*0.4 — matching the legacy
    # two-normal construction, whose "mean" was the location parameter.
    def test_skew_normal(self) -> None:
        delta = 4.0 / sqrt(1.0 + 16.0)
        expected_mean = 500.0 + 100.0 * delta * sqrt(2.0 / pi)
        expected_std = 100.0 * sqrt(1.0 - 2.0 * delta**2 / pi)
        result = sample_from_distribution(_CONFIGS[DistributionType.SKEW_NORMAL], 20000, rng=np.random.default_rng(2))
        assert abs(float(result.mean()) - expected_mean) < 3.0
        assert abs(float(result.std()) - expected_std) < 3.0
        # Positive skew puts the median below the mean.
        assert float(np.median(result)) < float(result.mean())

    # Moment-matched lognormal: mean/std_dev describe the lognormal itself,
    # so 20000 draws from LogNormal(mean=150, std_dev=60) should have sample
    # mean ~150 and sample std ~60.
    def test_lognormal(self) -> None:
        result = sample_from_distribution(_CONFIGS[DistributionType.LOGNORMAL], 20000, rng=np.random.default_rng(3))
        assert abs(float(result.mean()) - 150.0) < 3.0
        assert abs(float(result.std()) - 60.0) < 3.0

    # Uniform over [10, 100]: draws come from [min, max+1) then clip, so both
    # endpoints appear and the mean sits near (10 + 101)/2 = 55.5.
    def test_uniform(self) -> None:
        result = sample_from_distribution(_CONFIGS[DistributionType.UNIFORM], 20000, rng=np.random.default_rng(4))
        values = set(result.tolist())
        assert 10 in values
        assert 100 in values
        assert abs(float(result.mean()) - 55.5) < 1.0

    # Poisson(10): sample mean and variance both ~10.
    def test_poisson(self) -> None:
        result = sample_from_distribution(_CONFIGS[DistributionType.POISSON], 20000, rng=np.random.default_rng(5))
        assert abs(float(result.mean()) - 10.0) < 0.3
        assert abs(float(result.var()) - 10.0) < 0.5

    # Fixed with mean=99.9 returns the truncated constant 99 for every draw.
    def test_fixed(self) -> None:
        result = sample_from_distribution(_CONFIGS[DistributionType.FIXED], 100, rng=np.random.default_rng(6))
        assert all(v == 99 for v in result)


class TestRepeatedVariablesAreIndependent:
    # The skew-normal compilation only works if its two Normal(0, 1) draws are
    # independent. Var(X + Y) = 2 for independent standard normals; identical
    # (perfectly correlated) streams — the old functional prototype's seeding
    # bug — would give Var(X + X) = 4.
    def test_sum_of_two_standard_normals_has_variance_two(self) -> None:
        expression = Expression("Normal(0, 1) + Normal(0, 1)", allow_time=False)
        draws = np.asarray(expression.sample(rng=np.random.default_rng(7), size=20000))
        assert abs(float(draws.var()) - 2.0) < 0.1


class TestSampleLengths:
    # A plain int is repeated as-is: 5 draws of 42 are exactly [42]*5, with no
    # random draws consumed.
    def test_int_repeats_constant(self) -> None:
        result = sample_lengths(42, 5)
        assert result.tolist() == [42, 42, 42, 42, 42]

    # A legacy block compiled through compile_legacy_distribution samples the
    # same distribution sample_from_distribution did: Normal(100, 10) clipped
    # to [0, 1000], so 5000 draws of each land within 1 token in mean and std.
    def test_compiled_block_matches_sample_from_distribution(self) -> None:
        config = Distribution(type=DistributionType.NORMAL, mean=100.0, min=0, max=1000, std_dev=10.0)
        compiled = compile_legacy_distribution(config)
        assert compiled == "floor(Min(Max(Normal(100, 10), 0), 1000) + 1/2)"
        via_lengths = sample_lengths(compiled, 5000, np.random.default_rng(12))
        direct = sample_from_distribution(config, 5000, np.random.default_rng(12))
        assert abs(via_lengths.mean() - direct.mean()) < 1.0
        assert abs(via_lengths.std() - direct.std()) < 1.0

    # An integer-valued expression string samples as written: floor(Uniform(10, 20))
    # draws are integers in [10, 20], and no bound is clamped on top
    # (the expression author owns the range).
    def test_expression_string_samples_ints(self) -> None:
        result = sample_lengths("floor(Uniform(10, 20))", 1000, np.random.default_rng(13))
        assert np.issubdtype(result.dtype, np.integer)
        assert result.min() >= 10
        assert result.max() <= 20

    # Same seed, same array for the expression path.
    def test_expression_string_reproducible(self) -> None:
        a = sample_lengths("floor(Normal(100, 10))", 50, np.random.default_rng(14))
        b = sample_lengths("floor(Normal(100, 10))", 50, np.random.default_rng(14))
        np.testing.assert_array_equal(a, b)

    # count must be positive, matching sample_from_distribution's contract.
    def test_nonpositive_count_rejected(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            sample_lengths(42, 0)


class TestDegenerateConfigs:
    # std_dev=0 normal collapses to the constant mean: every draw is
    # round(clip(250.4)) = 250.
    def test_normal_zero_std_dev_is_constant(self) -> None:
        config = Distribution(type=DistributionType.NORMAL, mean=250.4, min=0, max=1000, std_dev=0.0)
        result = sample_from_distribution(config, 50, rng=np.random.default_rng(8))
        assert all(v == 250 for v in result)

    # std_dev=0 skew_normal also collapses to the constant mean; the skew
    # parameter has nothing to act on.
    def test_skew_normal_zero_std_dev_is_constant(self) -> None:
        config = Distribution(type=DistributionType.SKEW_NORMAL, mean=250.4, min=0, max=1000, std_dev=0.0, skew=5.0)
        result = sample_from_distribution(config, 50, rng=np.random.default_rng(9))
        assert all(v == 250 for v in result)

    # skew=0 skew_normal degenerates to a plain normal: mean ~500, std ~100
    # over 20000 draws.
    def test_skew_normal_zero_skew_is_plain_normal(self) -> None:
        config = Distribution(type=DistributionType.SKEW_NORMAL, mean=500.0, min=0, max=10000, std_dev=100.0, skew=0.0)
        result = sample_from_distribution(config, 20000, rng=np.random.default_rng(10))
        assert abs(float(result.mean()) - 500.0) < 3.0
        assert abs(float(result.std()) - 100.0) < 3.0


# Pure-numpy two-sample Kolmogorov-Smirnov statistic: maximum vertical distance
# between the empirical CDFs of two 1-D sample arrays (0.0 for identical samples).
def _ks_statistic(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    sa = np.sort(a)
    sb = np.sort(b)
    grid = np.concatenate([sa, sb])
    cdf_a = np.searchsorted(sa, grid, side="right") / len(sa)
    cdf_b = np.searchsorted(sb, grid, side="right") / len(sb)
    return float(np.max(np.abs(cdf_a - cdf_b)))


# Reference pre-migration numpy sampler for Distribution configs, matching the
# exact formulas sample_from_distribution used before delegating to Expression.
def _legacy_sample_from_distribution(
    config: Distribution,
    count: int,
    rng: np.random.Generator,
    *,
    integer: bool = True,
) -> NDArray[np.float64]:
    if config.type == DistributionType.FIXED:
        if integer:
            return np.full(count, float(int(config.mean)), dtype=np.float64)
        return np.full(count, float(np.clip(config.mean, config.min, config.max)), dtype=np.float64)
    if config.type == DistributionType.NORMAL:
        samples = rng.normal(loc=config.mean, scale=config.std_dev, size=count)
    elif config.type == DistributionType.SKEW_NORMAL:
        delta = config.skew / sqrt(1.0 + config.skew**2)
        u0 = rng.standard_normal(count)
        v = rng.standard_normal(count)
        u1 = delta * u0 + sqrt(1.0 - delta**2) * v
        z = np.where(u0 >= 0, u1, -u1)
        samples = config.mean + config.std_dev * z
    elif config.type == DistributionType.LOGNORMAL:
        if config.std_dev <= 0:
            samples = np.full(count, config.mean, dtype=np.float64)
        else:
            sigma_sq = log(1.0 + (config.std_dev / config.mean) ** 2)
            mu = log(config.mean) - sigma_sq / 2.0
            samples = rng.lognormal(mean=mu, sigma=sqrt(sigma_sq), size=count)
    elif config.type == DistributionType.UNIFORM:
        samples = rng.uniform(low=config.min, high=config.max + int(integer), size=count)
    elif config.type == DistributionType.POISSON:
        lam = config.mean if config.mean > 0 else 1.0
        samples = rng.poisson(lam=lam, size=count).astype(np.float64)
    else:
        raise AssertionError(f"Unexpected type: {config.type}")
    clipped = np.clip(samples, config.min, config.max)
    if not integer:
        return clipped.astype(np.float64)
    return np.clip(np.round(clipped), config.min, config.max).astype(np.float64)


# Reference pre-migration numpy sampler for generate_distribution (min-shifted
# lognormal, [min, max] uniform, clipped and rounded to integers).
def _legacy_generate_distribution(
    min_val: int,
    max_val: int,
    mean: float,
    std_dev: float,
    count: int,
    dist_type: str,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    if dist_type == "fixed":
        return np.full(count, float(int(mean)), dtype=np.float64)
    if dist_type == "uniform":
        samples = rng.uniform(low=min_val, high=max_val, size=count)
    elif dist_type == "lognormal":
        shifted_mean = mean - min_val
        if shifted_mean <= 0:
            shifted_mean = 1.0
        sigma_sq = log(1.0 + (std_dev / shifted_mean) ** 2)
        mu = log(shifted_mean) - sigma_sq / 2.0
        samples = rng.lognormal(mean=mu, sigma=sqrt(sigma_sq), size=count) + min_val
    elif dist_type == "normal":
        samples = rng.normal(loc=mean, scale=std_dev, size=count)
    else:
        raise AssertionError(f"Unexpected dist_type: {dist_type}")
    return np.clip(np.round(np.clip(samples, min_val, max_val)), min_val, max_val).astype(np.float64)


# Asymptotic two-sample KS threshold at alpha = 1e-4 for equal sample sizes n:
# D_crit = 2.23 * sqrt(2 / n) (~0.0182 at n=30000).
def _ks_threshold(n: int) -> float:
    return 2.23 * sqrt(2.0 / n)


class TestShapeMatchesLegacySampler:
    # Full-distribution KS check across all six DistributionTypes (including both
    # positive and negative skew_normal and tight-bound clipping tails): 30000 draws
    # from the expression-backed sampler match the reference numpy sampler's CDF.
    @pytest.mark.parametrize(
        ("label", "config"),
        [
            ("normal-wide", _CONFIGS[DistributionType.NORMAL]),
            ("normal-clipped", Distribution(type=DistributionType.NORMAL, mean=500.0, min=450, max=550, std_dev=100.0)),
            ("skew-pos", _CONFIGS[DistributionType.SKEW_NORMAL]),
            (
                "skew-neg",
                Distribution(type=DistributionType.SKEW_NORMAL, mean=500.0, min=-10000, max=10000, std_dev=100.0, skew=-4.0),
            ),
            ("lognormal-wide", _CONFIGS[DistributionType.LOGNORMAL]),
            (
                "lognormal-clipped",
                Distribution(type=DistributionType.LOGNORMAL, mean=150.0, min=100, max=200, std_dev=60.0),
            ),
            ("uniform-wide", _CONFIGS[DistributionType.UNIFORM]),
            ("poisson-wide", _CONFIGS[DistributionType.POISSON]),
            ("poisson-clipped", Distribution(type=DistributionType.POISSON, mean=10.0, min=5, max=12)),
            ("fixed", _CONFIGS[DistributionType.FIXED]),
        ],
        ids=lambda x: x if isinstance(x, str) else "",
    )
    def test_ks_matches_legacy_integer_sampler(self, label: str, config: Distribution) -> None:
        n = 30000
        actual = sample_from_distribution(config, n, rng=np.random.default_rng(101)).astype(np.float64)
        expected = _legacy_sample_from_distribution(config, n, rng=np.random.default_rng(202), integer=True)
        assert _ks_statistic(actual, expected) < _ks_threshold(n), f"{label} diverged from legacy CDF"

    # Negative skew flips the tail: location 500, scale 100, shape a=-4 produces
    # E[X] = loc + scale*delta*sqrt(2/pi) ~ 422.6 with median above mean.
    def test_skew_normal_negative_skew_moments_and_direction(self) -> None:
        delta = -4.0 / sqrt(1.0 + 16.0)
        expected_mean = 500.0 + 100.0 * delta * sqrt(2.0 / pi)
        expected_std = 100.0 * sqrt(1.0 - 2.0 * delta**2 / pi)
        config = Distribution(type=DistributionType.SKEW_NORMAL, mean=500.0, min=-10000, max=10000, std_dev=100.0, skew=-4.0)
        result = sample_from_distribution(config, 30000, rng=np.random.default_rng(15))
        assert abs(float(result.mean()) - expected_mean) < 3.0
        assert abs(float(result.std()) - expected_std) < 3.0
        assert float(np.median(result)) > float(result.mean())

    # Tight integer Uniform(10, 15) rounds and clips draws from [10, 16): every
    # integer in 10..15 matches the legacy sampler's empirical probability within 0.01
    # (preserving the half-weight left edge at 10 and clipped right edge at 15).
    def test_tight_uniform_endpoint_pmf_matches_legacy(self) -> None:
        n = 30000
        config = Distribution(type=DistributionType.UNIFORM, min=10, max=15, mean=12.0)
        actual = sample_from_distribution(config, n, rng=np.random.default_rng(31))
        expected = _legacy_sample_from_distribution(config, n, rng=np.random.default_rng(32), integer=True).astype(int)
        for k in range(10, 16):
            p_actual = float(np.mean(actual == k))
            p_expected = float(np.mean(expected == k))
            assert abs(p_actual - p_expected) < 0.01, f"value {k}: {p_actual:.4f} vs {p_expected:.4f}"


class TestFractionalModeEquivalence:
    # Every DistributionType works in fractional mode (integer=False) and matches
    # the legacy fractional numpy CDF, without the integer-only +1 shift on uniform.
    @pytest.mark.parametrize(
        "dist_type",
        list(DistributionType),
        ids=lambda d: d.value,
    )
    def test_fractional_mode_matches_legacy_for_every_type(self, dist_type: DistributionType) -> None:
        configs = {
            DistributionType.NORMAL: Distribution(type=DistributionType.NORMAL, mean=5.0, min=0, max=20, std_dev=2.0),
            DistributionType.SKEW_NORMAL: Distribution(
                type=DistributionType.SKEW_NORMAL, mean=5.0, min=-20, max=30, std_dev=2.0, skew=-3.0
            ),
            DistributionType.LOGNORMAL: Distribution(type=DistributionType.LOGNORMAL, mean=4.0, min=0, max=50, std_dev=1.5),
            DistributionType.UNIFORM: Distribution(type=DistributionType.UNIFORM, mean=0.0, min=1, max=5),
            DistributionType.POISSON: Distribution(type=DistributionType.POISSON, mean=6.0, min=0, max=30),
            DistributionType.FIXED: Distribution(type=DistributionType.FIXED, mean=2.75, min=0, max=10),
        }
        assert set(configs) == set(DistributionType)
        config = configs[dist_type]
        n = 30000
        actual = sample_from_distribution(config, n, rng=np.random.default_rng(41), integer=False)
        expected = _legacy_sample_from_distribution(config, n, rng=np.random.default_rng(42), integer=False)
        assert actual.dtype == np.float64
        assert _ks_statistic(actual, expected) < _ks_threshold(n)
        if dist_type in (
            DistributionType.NORMAL,
            DistributionType.SKEW_NORMAL,
            DistributionType.LOGNORMAL,
            DistributionType.UNIFORM,
        ):
            assert np.any(actual != np.round(actual))
        if dist_type == DistributionType.UNIFORM:
            assert actual.min() >= 1.0 and actual.max() <= 5.0
            assert abs(float(actual.mean()) - 3.0) < 0.05

    # Fractional sample_values over compiled legacy blocks matches sample_from_distribution
    # for non-fixed types, while FIXED stays unclamped so default min=10 never clips sub-second waits.
    def test_fractional_sample_values_fixed_unclamped_and_others_match(self) -> None:
        fixed = compile_legacy_distribution(Distribution(type=DistributionType.FIXED, mean=0.25), integer=False)
        np.testing.assert_array_equal(sample_values(fixed, 4, np.random.default_rng(0), integer=False), np.full(4, 0.25))
        uniform = Distribution(type=DistributionType.UNIFORM, min=1, max=5, mean=3.0)
        compiled_uniform = compile_legacy_distribution(uniform, integer=False)
        via_values = sample_values(compiled_uniform, 50, np.random.default_rng(51), integer=False)
        direct = sample_from_distribution(uniform, 50, np.random.default_rng(51), integer=False)
        np.testing.assert_array_equal(via_values, direct)


class TestGenerateDistributionEquivalence:
    # All four generate_distribution types match the pre-migration numpy sampler's
    # CDF (including min-shifted lognormal and [min, max] uniform without +1).
    @pytest.mark.parametrize(
        ("dist_type", "min_val", "max_val", "mean", "std_dev"),
        [
            ("normal", 10, 1000, 500.0, 100.0),
            ("normal", 450, 550, 500.0, 100.0),
            ("lognormal", 100, 100000, 250.0, 60.0),
            ("uniform", 10, 100, 50.0, 0.0),
            ("fixed", 0, 1000, 99.9, 0.0),
        ],
        ids=["normal-wide", "normal-clipped", "lognormal-shifted", "uniform", "fixed"],
    )
    def test_ks_matches_legacy_generate_distribution(
        self, dist_type: str, min_val: int, max_val: int, mean: float, std_dev: float
    ) -> None:
        n = 30000
        actual = generate_distribution(
            min=min_val,
            max=max_val,
            mean=mean,
            std_dev=std_dev,
            total_count=n,
            dist_type=dist_type,
            rng=np.random.default_rng(61),
        ).astype(np.float64)
        expected = _legacy_generate_distribution(min_val, max_val, mean, std_dev, n, dist_type, np.random.default_rng(62))
        assert _ks_statistic(actual, expected) < _ks_threshold(n)
        if dist_type == "lognormal":
            assert actual.min() >= min_val
            assert abs(float(actual.mean()) - mean) < 3.0
            assert abs(float(actual.std()) - std_dev) < 3.0
        if dist_type == "uniform":
            assert abs(float(actual.mean()) - 55.0) < 1.0

    # Degenerate generate_distribution edges: lognormal with mean <= min falls back
    # to shifted_mean=1.0; lognormal std_dev=0 returns constant min+shifted_mean;
    # uniform min==max returns min; fixed truncates 99.9 to 99; rng=None varies.
    def test_generate_distribution_degenerate_and_unseeded(self) -> None:
        shifted_fallback = generate_distribution(
            min=100, max=1000, mean=50.0, std_dev=0.0, total_count=10, dist_type="lognormal", rng=np.random.default_rng(70)
        )
        np.testing.assert_array_equal(shifted_fallback, np.full(10, 101))

        zero_std_ln = generate_distribution(
            min=100, max=1000, mean=250.0, std_dev=0.0, total_count=10, dist_type="lognormal", rng=np.random.default_rng(71)
        )
        np.testing.assert_array_equal(zero_std_ln, np.full(10, 250))

        point_uniform = generate_distribution(
            min=42, max=42, mean=42.0, std_dev=0.0, total_count=10, dist_type="uniform", rng=np.random.default_rng(72)
        )
        np.testing.assert_array_equal(point_uniform, np.full(10, 42))

        fixed_trunc = generate_distribution(
            min=0, max=50, mean=99.9, std_dev=0.0, total_count=10, dist_type="fixed", rng=np.random.default_rng(73)
        )
        np.testing.assert_array_equal(fixed_trunc, np.full(10, 99))

        a = generate_distribution(min=10, max=1000, mean=500.0, std_dev=100.0, total_count=100, dist_type="normal")
        b = generate_distribution(min=10, max=1000, mean=500.0, std_dev=100.0, total_count=100, dist_type="normal")
        assert not np.array_equal(a, b)
