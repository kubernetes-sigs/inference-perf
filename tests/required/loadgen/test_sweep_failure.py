# Copyright 2026 The Kubernetes Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""sweep_failure, which decides whether main_cli exits 1 after a load.sweep run that ran no stage."""

from inference_perf.config import SweepConfig, StandardLoadStage
from inference_perf.config.loadgen import StageGenType
from inference_perf.main import sweep_failure

SWEEP = SweepConfig(type=StageGenType.LINEAR, num_requests=8, timeout=2.0, num_stages=2, stage_duration=1)
GENERATED = [StandardLoadStage(rate=1.0, duration=1), StandardLoadStage(rate=2.0, duration=1)]
PROBE_ERROR = "Loadgen preprocessing failed to gather enough samples to determine saturation"


# A sweep whose probe failed, not interrupted: the reason names the probe and its error.
def test_failed_probe_is_a_failure() -> None:
    failure = sweep_failure(SWEEP, PROBE_ERROR, [], interrupted=False)

    assert failure == f"load.sweep ran no stages: the saturation probe failed: {PROBE_ERROR}"


# The same failed probe while the run was interrupted (Ctrl+C): not reported as a sweep failure.
def test_interrupted_run_is_not_a_failure() -> None:
    assert sweep_failure(SWEEP, PROBE_ERROR, [], interrupted=True) is None


# A sweep with no probe error and no stages, as with num_workers: 0, where the probe never runs.
def test_sweep_that_generated_no_stages_is_a_failure() -> None:
    failure = sweep_failure(SWEEP, None, [], interrupted=False)

    assert failure == "load.sweep ran no stages: the saturation probe runs only with load.num_workers above 0"


# A sweep that generated two stages and had no probe error: no failure.
def test_sweep_that_generated_stages_is_not_a_failure() -> None:
    assert sweep_failure(SWEEP, None, GENERATED, interrupted=False) is None


# No sweep: a run with no stages is not this function's concern.
def test_run_without_sweep_is_not_a_failure() -> None:
    assert sweep_failure(None, PROBE_ERROR, [], interrupted=False) is None
