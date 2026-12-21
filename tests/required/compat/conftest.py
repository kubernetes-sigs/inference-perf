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
"""Fixtures for the frozen 1.x compatibility suite: the installed console scripts and one finished run."""

import shutil
import subprocess
import sysconfig
from pathlib import Path
from typing import Callable, Tuple

import pytest

CONFIGS = Path(__file__).resolve().parent / "configs"

RUN_TIMEOUT_SEC = 300


# Runs a [project.scripts] command, e.g. ("inference-perf", "--help"), as a user does: the installed script
# from this interpreter's scripts directory (else PATH), never its Python entry point. Fails if it is not installed.
def _run_console_script(name: str, *args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    executable = shutil.which(name, path=sysconfig.get_path("scripts")) or shutil.which(name)
    if executable is None:
        pytest.fail(f"{name} is not installed; install the project (pdm sync) so its console scripts exist")
    return subprocess.run([executable, *args], cwd=cwd, capture_output=True, text=True, timeout=RUN_TIMEOUT_SEC, check=False)


# The runner above, for tests: cli("inference-perf-convert", "vllm-bench", ..., cwd=tmp_path).
@pytest.fixture
def cli() -> Callable[..., subprocess.CompletedProcess[str]]:
    return _run_console_script


# One finished run of configs/mock.yaml (mock server, mock data, one 1 s stage), shared by the session.
# Returns the finished process and the directory it wrote its reports to.
@pytest.fixture(scope="session")
def finished_run(tmp_path_factory: pytest.TempPathFactory) -> Tuple[subprocess.CompletedProcess[str], Path]:
    work_dir = tmp_path_factory.mktemp("compat_run")
    report_dir = work_dir / "reports"
    result = _run_console_script(
        "inference-perf",
        "-c",
        str(CONFIGS / "mock.yaml"),
        "--storage.local_storage.path",
        str(report_dir),
        cwd=work_dir,
    )
    return result, report_dir
