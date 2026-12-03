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
# Generated typed stub for distributed_pb2_grpc.py; do not edit by hand.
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
