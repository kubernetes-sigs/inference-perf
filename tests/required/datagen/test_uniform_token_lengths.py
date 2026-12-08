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

"""Regression tests for uniform token-length sampling in datagen."""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from inference_perf.config import Distribution, DistributionType
from inference_perf.datagen.datagen_utils import pregenerate_lengths
from inference_perf.utils.numeric.distribution import generate_distribution, sample_from_distribution, sample_lengths

_LENGTH_SAMPLERS = pytest.mark.parametrize(
    "sample", [pregenerate_lengths, sample_lengths], ids=["random-synthetic", "shared-prefix"]
)


@_LENGTH_SAMPLERS
# Both paths must give lengths 1, 2 and 3 roughly one third of 100,000 draws each.
def test_uniform_token_lengths_have_equal_weights(
    sample: Callable[[Distribution, int, np.random.Generator], NDArray[np.int_]],
) -> None:
    spec = Distribution(type=DistributionType.UNIFORM, min=1, max=3)
    count = 100_000
    lengths = sample(spec, count, np.random.default_rng(42))
    assert np.issubdtype(lengths.dtype, np.integer)
    values, frequencies = np.unique(lengths, return_counts=True)
    np.testing.assert_array_equal(values, [1, 2, 3])
    np.testing.assert_allclose(frequencies / count, [1 / 3] * 3, rtol=0, atol=0.01)


@_LENGTH_SAMPLERS
# Both paths must return only 8 when both bounds are 8.
def test_point_uniform_token_length(
    sample: Callable[[Distribution, int, np.random.Generator], NDArray[np.int_]],
) -> None:
    spec = Distribution(type=DistributionType.UNIFORM, min=8, max=8)
    np.testing.assert_array_equal(sample(spec, 5, np.random.default_rng(42)), [8] * 5)


@_LENGTH_SAMPLERS
# Both paths reject a request to sample zero lengths, even for a uniform block.
def test_uniform_token_lengths_reject_zero_count(
    sample: Callable[[Distribution, int, np.random.Generator], NDArray[np.int_]],
) -> None:
    spec = Distribution(type=DistributionType.UNIFORM, min=1, max=3)
    with pytest.raises(ValueError, match="positive"):
        sample(spec, 0, np.random.default_rng(42))


# Five configured requests beat a run count of three; each gets two input lengths.
def test_uniform_token_length_count_respects_config_and_batch_size() -> None:
    spec = Distribution(type=DistributionType.UNIFORM, min=1, max=3, total_count=5)
    assert pregenerate_lengths(spec, 3, np.random.default_rng(42), per_request=2).shape == (10,)


# A seeded non-uniform block still follows the original sampler in each generator path.
def test_normal_token_length_streams_are_unchanged() -> None:
    spec = Distribution(type=DistributionType.NORMAL, min=1, max=20, mean=10, std_dev=3)
    seed = 42
    count = 100
    np.testing.assert_array_equal(
        pregenerate_lengths(spec, count, np.random.default_rng(seed)),
        generate_distribution(1, 20, 10, 3, count, "normal", np.random.default_rng(seed)),
    )
    np.testing.assert_array_equal(
        sample_lengths(spec, count, np.random.default_rng(seed)),
        sample_from_distribution(spec, count, np.random.default_rng(seed)),
    )
