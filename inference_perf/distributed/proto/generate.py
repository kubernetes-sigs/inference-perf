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
"""Regenerate protobuf and gRPC stubs from ``distributed.proto``.

Run via ``pdm run python -m inference_perf.distributed.proto.generate``.
Pass ``--check`` to verify the committed stubs match ``distributed.proto``
without modifying files.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PROTO_DIR = Path(__file__).resolve().parent
PROTO_FILE = PROTO_DIR / "distributed.proto"
GENERATED_FILES = (
    "distributed_pb2.py",
    "distributed_pb2.pyi",
    "distributed_pb2_grpc.py",
    "distributed_pb2_grpc.pyi",
)

LICENSE_HEADER = """# Copyright 2026 The Kubernetes Authors.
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
"""

GRPC_PYI_STUB = f"""{LICENSE_HEADER}# Generated typed stub for distributed_pb2_grpc.py; do not edit by hand.
# Regenerate with: pdm run python -m inference_perf.distributed.proto.generate

from collections.abc import AsyncIterable, AsyncIterator, Iterable, Iterator
import grpc
import grpc.aio
from . import distributed_pb2 as _pb2

class DistributedLoadGenStub:
    def __init__(self, channel: grpc.Channel | grpc.aio.Channel) -> None: ...
    def ControlStream(
        self,
        request_iterator: AsyncIterator[_pb2.WorkerMessage] | Iterator[_pb2.WorkerMessage] | None = None,
        timeout: float | None = None,
        metadata: tuple[tuple[str, str | bytes], ...] | None = None,
        credentials: grpc.CallCredentials | None = None,
        wait_for_ready: bool | None = None,
        compression: grpc.Compression | None = None,
    ) -> grpc.aio.StreamStreamCall[_pb2.WorkerMessage, _pb2.CoordinatorMessage]: ...
    def UploadArtifactChunk(
        self,
        request_iterator: AsyncIterable[_pb2.ArtifactChunkUpload] | Iterable[_pb2.ArtifactChunkUpload] | None = None,
        timeout: float | None = None,
        metadata: tuple[tuple[str, str | bytes], ...] | None = None,
        credentials: grpc.CallCredentials | None = None,
        wait_for_ready: bool | None = None,
        compression: grpc.Compression | None = None,
    ) -> grpc.aio.StreamUnaryCall[_pb2.ArtifactChunkUpload, _pb2.ArtifactChunkAck]: ...

class DistributedLoadGenServicer:
    def ControlStream(
        self,
        request_iterator: AsyncIterator[_pb2.WorkerMessage],
        context: grpc.aio.ServicerContext[_pb2.WorkerMessage, _pb2.CoordinatorMessage],
    ) -> AsyncIterator[_pb2.CoordinatorMessage]: ...
    async def UploadArtifactChunk(
        self,
        request_iterator: AsyncIterator[_pb2.ArtifactChunkUpload],
        context: grpc.aio.ServicerContext[_pb2.ArtifactChunkUpload, _pb2.ArtifactChunkAck],
    ) -> _pb2.ArtifactChunkAck: ...

def add_DistributedLoadGenServicer_to_server(
    servicer: DistributedLoadGenServicer,
    server: grpc.Server | grpc.aio.Server,
) -> None: ...
"""


def _fix_grpc_import(source: str) -> str:
    """Use package-relative import so the generated module works inside inference_perf."""
    return re.sub(
        r"^import distributed_pb2 as distributed__pb2$",
        "from . import distributed_pb2 as distributed__pb2",
        source,
        flags=re.MULTILINE,
    )


def _strip_type_ignore(source: str) -> str:
    """Remove bare type-ignore comments emitted by protoc so check_type_escapes stays clean."""
    return re.sub(r"\s*#\s*type:\s*ignore(?:\[[^\]]*\])?", "", source)


def _strictify_pb2_pyi(source: str) -> str:
    """Parameterize bare _Mapping emitted by protoc --pyi_out for mypy --strict."""
    return re.sub(r"(?<!as )\b_Mapping\b(?!\[)", "_Mapping[str, object]", source)


def render_generated_files() -> dict[str, str]:
    """Run grpc_tools.protoc into a temp directory and return filename -> formatted content."""
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        cmd = [
            sys.executable,
            "-m",
            "grpc_tools.protoc",
            f"-I{PROTO_DIR}",
            f"--python_out={out_dir}",
            f"--pyi_out={out_dir}",
            f"--grpc_python_out={out_dir}",
            str(PROTO_FILE),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"protoc failed ({result.returncode}): {result.stderr.strip()}")

        rendered: dict[str, str] = {}
        pb2_src = _strip_type_ignore((out_dir / "distributed_pb2.py").read_text(encoding="utf-8"))
        rendered["distributed_pb2.py"] = LICENSE_HEADER + pb2_src

        pb2_pyi = _strictify_pb2_pyi((out_dir / "distributed_pb2.pyi").read_text(encoding="utf-8"))
        rendered["distributed_pb2.pyi"] = LICENSE_HEADER + pb2_pyi

        grpc_src = _strip_type_ignore(_fix_grpc_import((out_dir / "distributed_pb2_grpc.py").read_text(encoding="utf-8")))
        rendered["distributed_pb2_grpc.py"] = LICENSE_HEADER + grpc_src

        rendered["distributed_pb2_grpc.pyi"] = GRPC_PYI_STUB

        # Lint-fix and format generated Python and stub files with ruff so validate stays green.
        for name, content in list(rendered.items()):
            target = out_dir / name
            target.write_text(content, encoding="utf-8")
        targets = [str(out_dir / n) for n in GENERATED_FILES]
        fix = subprocess.run(
            [sys.executable, "-m", "ruff", "check", "--fix", *targets],
            capture_output=True,
            text=True,
            check=False,
        )
        if fix.returncode != 0:
            raise RuntimeError(f"ruff check --fix failed: {fix.stdout.strip()} {fix.stderr.strip()}")
        fmt = subprocess.run(
            [sys.executable, "-m", "ruff", "format", *targets],
            capture_output=True,
            text=True,
            check=False,
        )
        if fmt.returncode != 0:
            raise RuntimeError(f"ruff format failed: {fmt.stderr.strip()}")
        for name in GENERATED_FILES:
            rendered[name] = (out_dir / name).read_text(encoding="utf-8")
        return rendered


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if committed stubs differ from distributed.proto.")
    args = parser.parse_args()

    rendered = render_generated_files()
    if args.check:
        stale: list[str] = []
        for name, expected in rendered.items():
            path = PROTO_DIR / name
            if not path.exists() or path.read_text(encoding="utf-8") != expected:
                stale.append(name)
        if stale:
            print(
                f"Generated proto stubs are out of sync: {', '.join(stale)}. "
                "Run `pdm run python -m inference_perf.distributed.proto.generate`.",
                file=sys.stderr,
            )
            return 1
        print("Distributed proto stubs are in sync.")
        return 0

    for name, content in rendered.items():
        (PROTO_DIR / name).write_text(content, encoding="utf-8")
    print(f"Generated {', '.join(GENERATED_FILES)} in {PROTO_DIR}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
