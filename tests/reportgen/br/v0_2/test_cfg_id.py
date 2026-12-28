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
"""scenario.load.metadata.cfg_id, the id that runs of one workload share."""

from pathlib import Path
from typing import Dict

import pytest
import yaml

from inference_perf.client.server_metrics.base import StageRuntimeInfo, StageStatus
from inference_perf.config import read_config
from inference_perf.reportgen.br.v0_2 import build_partial_report

_LOAD: Dict[str, object] = {"type": "constant", "stages": [{"rate": 4, "duration": 30}]}
_WORKLOAD: Dict[str, object] = {
    "data": {"type": "synthetic", "input_distribution": {"type": "fixed", "mean": 100}},
    "load": _LOAD,
}


# The id a run of `config` reports. It is read from a file as the CLI does, because read_config writes the defaults into
# the config, among them a seed from the clock and a worker count from the cores of the machine.
def _cfg_id(tmp_path: Path, config: Dict[str, object]) -> str:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    stage = StageRuntimeInfo(stage_id=0, rate=4.0, start_time=0.0, end_time=30.0, status=StageStatus.COMPLETED)
    partial = build_partial_report([], None, run_uid="uid", config=read_config(str(path)), stage_info=stage)
    cfg_id = partial["scenario"]["load"]["metadata"]["cfg_id"]
    assert isinstance(cfg_id, str)
    return cfg_id


# Another seed or worker count, another server, a default written out -> still the same workload.
@pytest.mark.parametrize(
    "extra",
    [
        {"load": {**_LOAD, "base_seed": 7, "num_workers": 999}},
        {"server": {"type": "vllm", "model_name": "other", "base_url": "http://other:8000"}},
        {"api": {"type": "completion"}},
    ],
)
def test_runs_of_one_workload_share_their_cfg_id(tmp_path: Path, extra: Dict[str, object]) -> None:
    assert _cfg_id(tmp_path, {**_WORKLOAD, **extra}) == _cfg_id(tmp_path, _WORKLOAD)


# Another API option, input length or rate -> another workload.
@pytest.mark.parametrize(
    "changed",
    [
        {"api": {"type": "completion", "streaming": True}},
        {"data": {"type": "synthetic", "input_distribution": {"type": "fixed", "mean": 200}}},
        {"load": {"type": "constant", "stages": [{"rate": 5, "duration": 30}]}},
    ],
)
def test_another_workload_has_another_cfg_id(tmp_path: Path, changed: Dict[str, object]) -> None:
    assert _cfg_id(tmp_path, {**_WORKLOAD, **changed}) != _cfg_id(tmp_path, _WORKLOAD)
