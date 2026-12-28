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
"""Unit tests for max_stage_requests, which main.py uses to size the random and synthetic generators.

Those generators build their input and output lengths up front and look a record's lengths up by its
index, so a stage that draws more records than they built would read past the end.
"""

from pathlib import Path
import sys
from typing import Optional
from unittest.mock import Mock

import pytest

from inference_perf import main
from inference_perf.config import BatchJobConfig, BatchLoadStage, ConcurrentLoadStage, StandardLoadStage
from inference_perf.main import max_stage_requests


# Constant-rate stages of 2 req/s for 3 s and 1 req/s for 10 s draw 6 and 10 records: the most is 10.
def test_standard_stages_draw_rate_times_duration() -> None:
    assert max_stage_requests([StandardLoadStage(rate=2, duration=3), StandardLoadStage(rate=1, duration=10)]) == 10


# Concurrent stages of 7 and 4 requests draw 7 and 4 records: the most is 7.
def test_concurrent_stages_draw_their_request_count() -> None:
    stages = [
        ConcurrentLoadStage(num_requests=7, concurrency_level=1),
        ConcurrentLoadStage(num_requests=4, concurrency_level=1),
    ]
    assert max_stage_requests(stages) == 7


# A batch stage of jobs of 3 and 4 records draws 7, one record per line, and a batch stage of one job of 5
# draws 5: the most is 7.
def test_batch_stages_draw_the_lines_of_all_their_jobs() -> None:
    stages = [
        BatchLoadStage(batches=[BatchJobConfig(batch_size=3), BatchJobConfig(batch_size=4)]),
        BatchLoadStage(batches=[BatchJobConfig(batch_size=5)]),
    ]
    assert max_stage_requests(stages) == 7


# Sentinel exception used to stop main_cli right after datagen construction in sweep-sizing tests.
class _StopAfterDatagen(RuntimeError):
    pass


# main_cli derives sample_count = max(max_stage_requests(stages), sweep.num_requests) + 1 and
# hands it as total_count to both SyntheticDataGenerator and RandomDataGenerator for expression IO fields.
@pytest.mark.parametrize(
    ("data_type", "cls_name"), [("synthetic", "SyntheticDataGenerator"), ("random", "RandomDataGenerator")]
)
def test_main_cli_passes_sweep_sample_count_to_datagen(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, data_type: str, cls_name: str
) -> None:
    cfg_path = tmp_path / f"{data_type}_sweep.yml"
    cfg_path.write_text(
        "api:\n"
        "  type: completion\n"
        "data:\n"
        f"  type: {data_type}\n"
        "  input_distribution: 'floor(Uniform(10, 20))'\n"
        "  output_distribution: 'floor(Uniform(5, 10))'\n"
        "load:\n"
        "  type: constant\n"
        "  num_workers: 0\n"
        "  stages:\n"
        "    - rate: 2\n"
        "      duration: 3\n"
        "  sweep:\n"
        "    type: linear\n"
        "    num_requests: 25\n"
        "server:\n"
        "  type: mock\n"
        "  base_url: http://localhost:8000\n"
        "tokenizer:\n"
        "  pretrained_model_name_or_path: fake-tok\n"
    )
    seen: list[Optional[int]] = []

    # Fake datagen factory that records total_count and stops main_cli before running a benchmark.
    def fake_datagen(*args: object, total_count: Optional[int] = None, **kwargs: object) -> object:
        seen.append(total_count)
        raise _StopAfterDatagen()

    monkeypatch.setattr(sys, "argv", ["inference-perf", "--config_file", str(cfg_path)])
    monkeypatch.setattr(main, "CustomTokenizer", lambda _cfg: object())
    monkeypatch.setattr(main, cls_name, fake_datagen)

    with pytest.raises(_StopAfterDatagen):
        main.main_cli()

    assert seen == [26]


# Classify and pooling need only input lengths. A 2 req/s stage lasting 3 s must reach
# the synthetic generator with six samples plus the extra draw reserved by main_cli.
@pytest.mark.parametrize("api_type", ["classify", "pooling"])
def test_main_cli_without_output_distribution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, api_type: str) -> None:
    cfg_path = tmp_path / "input_only.yml"
    cfg_path.write_text(
        f"api: {{type: {api_type}}}\n"
        "data:\n"
        "  type: synthetic\n"
        "  input_distribution: 'floor(Uniform(10, 20))'\n"
        "load:\n"
        "  type: constant\n"
        "  num_workers: 0\n"
        "  stages: [{rate: 2, duration: 3}]\n"
        "server: {type: mock, base_url: 'http://localhost:8000'}\n"
        "tokenizer: {pretrained_model_name_or_path: fake-tok}\n"
    )
    datagen = Mock(side_effect=_StopAfterDatagen)
    monkeypatch.setattr(sys, "argv", ["inference-perf", "--config_file", str(cfg_path)])
    monkeypatch.setattr(main, "CustomTokenizer", lambda _cfg: object())
    monkeypatch.setattr(main, "SyntheticDataGenerator", datagen)

    with pytest.raises(_StopAfterDatagen):
        main.main_cli()

    assert datagen.call_args.args[0].type.value == api_type
    assert datagen.call_args.args[1].output_distribution is None
    assert datagen.call_args.kwargs["total_count"] == 7
