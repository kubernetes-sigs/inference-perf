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
"""Unit tests for how an unset ``max_wait_ms`` follows the longest wait a replay config asks for."""

from typing import Dict

import pytest

from inference_perf.config.common import Distribution
from inference_perf.config.datagen.replay import UNCAPPED_WAIT_MS, SyntheticAgenticConfig, WekaTraceReplayConfig


# Waits that stay under 15s keep the inherited 15000ms. Longer ones raise it to the largest value the
# two knobs can produce (3 + 27 = 30s for the bimodal expression), and an unbounded one lifts the limit.
# An explicit max_wait_ms is kept.
@pytest.mark.parametrize(
    ("knobs", "expected_ms"),
    [
        ({}, 15_000),
        ({"tool_call_latency_sec": "2.5"}, 15_000),
        ({"tool_call_latency_sec": "45"}, 45_000),
        ({"tool_call_latency_sec": "Uniform(1, 3) + Binomial(1, 0.45) * Uniform(8, 27)"}, 30_000),
        ({"user_think_time_sec": Distribution(type="lognormal", min=5, max=300, mean=45, std_dev=40)}, 300_000),
        ({"tool_call_latency_sec": "45", "user_think_time_sec": "20"}, 45_000),
        ({"tool_call_latency_sec": "LogNormal(0.9, 0.85)", "user_think_time_sec": "20"}, UNCAPPED_WAIT_MS),
        ({"tool_call_latency_sec": "45", "max_wait_ms": 30_000}, 30_000),
    ],
)
def test_synthetic_agentic_max_wait_follows_its_knobs(knobs: Dict[str, object], expected_ms: int) -> None:
    required = {"num_sessions": 1, "input_tokens_per_turn": "20", "output_tokens_per_turn": "10"}
    assert SyntheticAgenticConfig.model_validate({**required, **knobs}).max_wait_ms == expected_ms


# The documented 60s gap cap reaches the runtime, a 30s cap gives 30000ms and a disabled cap (0) lifts the
# limit. An explicit max_wait_ms is kept, and ignore_trace_delays means no wait at all, whatever else is set.
@pytest.mark.parametrize(
    ("knobs", "expected_ms"),
    [
        ({}, 60_000),
        ({"trace_idle_gap_cap_seconds": 30.0}, 30_000),
        ({"trace_idle_gap_cap_seconds": 1.0}, 15_000),
        ({"trace_idle_gap_cap_seconds": 0}, UNCAPPED_WAIT_MS),
        ({"max_wait_ms": 5_000}, 5_000),
        ({"ignore_trace_delays": True}, 0),
        ({"ignore_trace_delays": True, "max_wait_ms": 5_000}, 0),
    ],
)
def test_weka_max_wait_follows_its_gap_cap(knobs: Dict[str, object], expected_ms: int) -> None:
    assert WekaTraceReplayConfig.model_validate({"trace_files": ["a.json"], **knobs}).max_wait_ms == expected_ms
