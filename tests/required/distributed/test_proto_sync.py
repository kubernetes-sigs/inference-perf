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
"""Verification that the files generated from distributed.proto are current and stay forkserver-safe."""

from __future__ import annotations

import subprocess
import sys

from inference_perf.distributed.proto.generate import PROTO_DIR, render_generated_files


# Regenerates the descriptor-backed distributed_pb2.py and its .pyi type stub from distributed.proto in a temp
# directory and compares them against the committed files. Fails whenever distributed.proto changes without
# running inference_perf.distributed.proto.generate.
def test_distributed_proto_stubs_in_sync() -> None:
    rendered = render_generated_files()
    for name, expected in rendered.items():
        actual = (PROTO_DIR / name).read_text(encoding="utf-8")
        assert actual == expected, (
            f"{name} is out of sync with distributed.proto. Run `pdm run python -m inference_perf.distributed.proto.generate`."
        )


# Imports inference_perf and inference_perf.distributed with grpc blocked in sys.modules.
# Proves standalone imports work without the optional [distributed] extra and never load gRPC stubs eagerly.
def test_package_import_does_not_load_grpc() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules['grpc'] = None; "
                "import inference_perf, inference_perf.distributed; "
                "assert 'grpc.aio' not in sys.modules; "
                "assert 'inference_perf.distributed.proto.distributed_pb2_grpc' not in sys.modules; "
                "assert 'inference_perf.distributed.coordinator' not in sys.modules; "
                "assert 'inference_perf.distributed.worker' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
