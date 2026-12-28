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
"""Exit codes of the installed console scripts.

docs/versioning.md keeps the exit-code semantics of inference-perf and inference-perf-convert for all of 1.x.
inference-perf-convert, per docs/comparability.md: 0 when it converts, 2 when it refuses (nothing written), 1
when the peer tool itself would reject the arguments. inference-perf: 0 when a run finishes, 1 when the config
does not load, 2 when a flag is not accepted; no doc states these, so the tests pin what 1.0 does. Each test runs
the installed command in a subprocess, so the command names in pyproject.toml [project.scripts] are covered too.
"""

import subprocess
from pathlib import Path
from typing import Callable, Tuple

import yaml

from inference_perf.config import read_config

CliRunner = Callable[..., subprocess.CompletedProcess[str]]


# A finished run of configs/mock.yaml exits 0 and leaves its reports, config.yaml among them.
def test_finished_run_exits_0(finished_run: Tuple[subprocess.CompletedProcess[str], Path]) -> None:
    result, report_dir = finished_run
    assert result.returncode == 0, result.stderr[-2000:]
    assert (report_dir / "config.yaml").is_file()


# A config with a key the schema does not know (serverr:) exits 1 and runs nothing: no report directory.
def test_config_that_does_not_load_exits_1(cli: CliRunner, tmp_path: Path) -> None:
    config = yaml.safe_load((Path(__file__).resolve().parent / "configs" / "mock.yaml").read_text())
    config["serverr"] = config.pop("server")
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(config))
    report_dir = tmp_path / "reports"
    result = cli("inference-perf", "-c", str(config_file), "--storage.local_storage.path", str(report_dir), cwd=tmp_path)
    assert result.returncode == 1
    assert "serverr" in result.stderr
    assert not report_dir.exists()


# A flag the CLI does not accept (--no-such-flag) exits 2 with argparse's usage error.
def test_unknown_flag_exits_2(cli: CliRunner, tmp_path: Path) -> None:
    result = cli("inference-perf", "--no-such-flag", "1", cwd=tmp_path)
    assert result.returncode == 2
    assert "unrecognized arguments: --no-such-flag" in result.stderr


# vllm bench serve arguments from docs/comparability.md convert: exit 0, and the written file loads as a config.
def test_convert_exits_0_and_writes_a_config(cli: CliRunner, tmp_path: Path) -> None:
    out = tmp_path / "config.yaml"
    peer = ["--model", "m", "--dataset-name", "random", "--num-prompts", "600", "--request-rate", "40", "--ignore-eos"]
    result = cli(
        "inference-perf-convert", "vllm-bench", "--peer-version", "v0.34.0", "-o", str(out), "--", *peer, cwd=tmp_path
    )
    assert result.returncode == 0, result.stderr[-2000:]
    read_config(str(out))


# A peer flag with no equivalent (--temperature 0.7) is refused: exit 2, a REFUSE line on stderr, no file.
def test_convert_refusal_exits_2_and_writes_nothing(cli: CliRunner, tmp_path: Path) -> None:
    out = tmp_path / "config.yaml"
    peer = ["--model", "m", "--dataset-name", "random", "--temperature", "0.7"]
    result = cli(
        "inference-perf-convert", "vllm-bench", "--peer-version", "v0.34.0", "-o", str(out), "--", *peer, cwd=tmp_path
    )
    assert result.returncode == 2
    assert "REFUSE --temperature:" in result.stderr
    assert not out.exists()


# Peer arguments vllm bench serve itself rejects (--num-prompts abc is not an int) exit 1, with no file written.
def test_convert_peer_usage_error_exits_1(cli: CliRunner, tmp_path: Path) -> None:
    out = tmp_path / "config.yaml"
    peer = ["--model", "m", "--dataset-name", "random", "--num-prompts", "abc"]
    result = cli(
        "inference-perf-convert", "vllm-bench", "--peer-version", "v0.34.0", "-o", str(out), "--", *peer, cwd=tmp_path
    )
    assert result.returncode == 1
    assert "error:" in result.stderr
    assert not out.exists()
