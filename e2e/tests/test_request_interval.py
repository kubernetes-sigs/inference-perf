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
"""Does request_interval space the requests a real run sends?

The unit tests check the schedule a request_interval produces. Nothing there
shows that a config with ``request_interval`` and no ``load.type`` loads
through the CLI and puts requests on the wire with the gaps it describes.

Each run here points the CLI at the absorber, which records when every request
arrived, and reads the count and the gaps back off that recording. Wall-clock
gaps over a real socket are never exact, so the gap checks are on the middle
gap and on how much the gaps vary, not on each gap.
"""

import itertools
import statistics
from typing import Any, Dict, List

from utils.absorber import AbsorberServer
from utils.benchmark import run_benchmark_minimal
from utils.net import get_free_port
from utils.testdata import TEST_E2E_TESTDATA, extract_tarball

TEST_MODEL_TARBALL = TEST_E2E_TESTDATA / "models" / "google_gemma-3-270m.tar.gz"

# Spread of the gaps over their mean. Evenly spaced requests give about 0 and
# a Poisson process gives about 1, so 0.3 and 0.6 leave each side clear of the other.
MAX_EVEN_SPREAD = 0.3
MIN_RANDOM_SPREAD = 0.6


# One stage with the given request_interval and duration, mock prompts, one
# worker, and no load.type, which request_interval replaces. Only base_url and
# model_path are filled in by the test.
def _config(base_url: str, model_path: str, request_interval: float | str, duration: int) -> Dict[str, Any]:
    return {
        "api": {"type": "completion"},
        "data": {"type": "mock"},
        "load": {"stages": [{"request_interval": request_interval, "duration": duration}], "num_workers": 1},
        "server": {"type": "vllm", "model_name": model_path, "base_url": base_url},
        "tokenizer": {"pretrained_model_name_or_path": model_path},
        "report": {"request_lifecycle": {"summary": True, "per_stage": False, "per_request": False}},
    }


# Runs one stage against the absorber and returns the seconds between
# consecutive arrivals, e.g. arrivals at 0.0, 0.1 and 0.3 give [0.1, 0.2].
async def _arrival_gaps(request_interval: float | str, duration: int) -> List[float]:
    model_path = str(extract_tarball(TEST_MODEL_TARBALL))
    async with AbsorberServer(port=get_free_port(), model=model_path) as absorber:
        result = await run_benchmark_minimal(
            _config(absorber.base_url, model_path, request_interval, duration), timeout_sec=180
        )

    assert result.success, f"run failed (rc={result.return_code}):\n{result.stdout[-4000:]}"
    arrivals = sorted(request.arrival_s for request in absorber.requests)
    return [later - earlier for earlier, later in zip(arrivals, arrivals[1:], strict=False)]


# Spread of the gaps over their mean: gaps of 0.1, 0.1 and 0.1 give 0, and
# gaps drawn from an exponential give about 1.
def _relative_spread(gaps: List[float]) -> float:
    return statistics.pstdev(gaps) / statistics.fmean(gaps)


# request_interval: 0.1 for 3 seconds. Exactly 30 requests arrive (29 gaps),
# the middle gap is within 20ms of 0.1s, and the gaps barely vary.
async def test_a_numeric_request_interval_sends_evenly_spaced_requests() -> None:
    gaps = await _arrival_gaps(0.1, 3)

    assert len(gaps) + 1 == 30
    assert abs(statistics.median(gaps) - 0.1) <= 0.02, f"middle gap {statistics.median(gaps):.3f}s is not near 0.1s"
    assert _relative_spread(gaps) < MAX_EVEN_SPREAD, f"gaps vary too much for even spacing: {sorted(gaps)}"


# request_interval: "Exponential(10)" for 6 seconds, a Poisson process at 10
# per second. About 60 requests arrive (30 to 90 allowed), the mean gap is
# near 0.1s, and the gaps vary the way random arrivals do.
async def test_an_exponential_request_interval_sends_randomly_spaced_requests() -> None:
    gaps = await _arrival_gaps("Exponential(10)", 6)

    assert 30 <= len(gaps) + 1 <= 90, f"{len(gaps) + 1} requests arrived, expected about 60"
    assert 0.06 <= statistics.fmean(gaps) <= 0.16, f"mean gap {statistics.fmean(gaps):.3f}s is not near 0.1s"
    assert _relative_spread(gaps) > MIN_RANDOM_SPREAD, f"gaps are too even for random arrivals: {sorted(gaps)}"


# request_interval: "1/t" for 6 seconds, which is the rate t: requests where the area t^2/2
# reaches 1, 2, ... 18. Exactly 18 arrive, and the gaps shrink as the rate climbs: the first
# three average about 0.47s and the last three about 0.17s, so more than twice as long.
async def test_a_request_interval_over_time_sends_along_its_rate() -> None:
    gaps = await _arrival_gaps("1/t", 6)

    assert len(gaps) + 1 == 18
    early, late = statistics.fmean(gaps[:3]), statistics.fmean(gaps[-3:])
    assert early > 2 * late, f"gaps do not shrink the way the rate t climbs: early {early:.3f}s, late {late:.3f}s"


# request_interval: "Exponential(10 + 10*t)" for 6 seconds, random arrivals whose rate climbs from
# 10 to 70 per second (area 240). The draw is not seeded from the config, so the bounds are wide:
# 150 to 330 requests arrive, and more than 1.2 times as many land in the second half of the
# time between the first and last arrival as in the first half (2.2 times on average).
async def test_a_random_request_interval_over_time_speeds_up() -> None:
    gaps = await _arrival_gaps("Exponential(10 + 10*t)", 6)

    assert 150 <= len(gaps) + 1 <= 330, f"{len(gaps) + 1} requests arrived, expected about 240"
    since_first = list(itertools.accumulate(gaps))
    late = sum(1 for at in since_first if at > since_first[-1] / 2)
    early = len(since_first) - late
    assert late > 1.2 * early, f"arrivals do not speed up: {early} in the first half, {late} in the second"
