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
"""Frozen 1.0 configs keep loading.

docs/versioning.md: every valid 1.0 config continues to load and run without error in 1.x, and a deprecated
spelling keeps working until 2.0. Each file under configs/ is a config that is valid at 1.0. Together they use
every server.type, api.type, data.type and load.type, and every option the per-section examples of docs/config.md
show, except those marked experimental (load.type batch and api.async_polling, for example), which are outside the
contract.

Here every file is loaded; test_compat_cli_exit_codes.py and test_compat_report.py run mock.yaml end to end.

The files are frozen. A 1.x change that makes one fail is a breaking change: keep the old YAML working instead
of editing the file. A 2.0 that breaks one on purpose replaces this directory in the same PR.
"""

from pathlib import Path
from typing import List

import pytest

from inference_perf.config import read_config

CONFIGS = Path(__file__).resolve().parent / "configs"
FIXTURES: List[Path] = sorted(CONFIGS.glob("*.yaml"))


# The 1.0 files. A missing one fails test_fixtures_are_found, so deleting or renaming a file cannot pass quietly.
FROZEN_AT_1_0 = frozenset(
    {
        "anthropic_messages",
        "api_and_server_options",
        "audio_transcription",
        "audio_translation",
        "billsum_conversations",
        "cnn_dailymail",
        "concurrent",
        "conversation_replay",
        "deprecated_spellings",
        "deprecated_stage_timeout",
        "embeddings",
        "infinity_instruct",
        "load_options",
        "minimal",
        "mock",
        "ollama",
        "ollama_generate",
        "otel_trace_replay",
        "otel_trace_replay_files",
        "poisson",
        "random_prometheus_reports",
        "rerank",
        "responses",
        "sglang",
        "shared_prefix",
        "storage_observability_breakers",
        "sweep",
        "synthetic_agentic",
        "synthetic_expressions",
        "synthetic_multimodal",
        "tgi",
        "trace_replay",
        "tracelab_trace_replay",
        "visionarena",
        "vllm_generate",
        "vllm_generative_scoring",
        "weka_trace_replay",
    }
)


# Every name in FROZEN_AT_1_0, e.g. minimal and mock, is a file under configs/. An empty or misplaced directory
# would otherwise make every parametrized test below vanish and pass.
def test_fixtures_are_found() -> None:
    assert FROZEN_AT_1_0 <= {path.stem for path in FIXTURES}


# Each frozen file, e.g. configs/minimal.yaml, loads through read_config, the path `inference-perf -c` takes,
# with no error.
@pytest.mark.parametrize("path", FIXTURES, ids=[path.stem for path in FIXTURES])
def test_v1_config_loads(path: Path) -> None:
    read_config(str(path))


# num_groups: 2 and num_prompts_per_group: 4, the older spellings, still mean num_unique_system_prompts: 2 and
# num_users_per_system_prompt: 4, the names the loaded config is written back with.
def test_deprecated_shared_prefix_spellings_keep_their_meaning() -> None:
    config = read_config(str(CONFIGS / "deprecated_spellings.yaml"))
    shared_prefix = config.model_dump(mode="json", by_alias=True)["data"]["shared_prefix"]
    assert shared_prefix["num_unique_system_prompts"] == 2
    assert shared_prefix["num_users_per_system_prompt"] == 4


# A trace_session_replay stage's timeout: 600, the deprecated spelling, still means max_stage_duration: 600.
def test_deprecated_stage_timeout_keeps_its_meaning() -> None:
    config = read_config(str(CONFIGS / "deprecated_stage_timeout.yaml"))
    stage = config.model_dump(mode="json", by_alias=True)["load"]["stages"][0]
    assert stage["max_stage_duration"] == 600
