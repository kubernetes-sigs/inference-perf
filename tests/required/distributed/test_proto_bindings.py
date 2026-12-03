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
"""Unit tests for the descriptor-backed protobuf module and the hand-written gRPC bindings."""

from __future__ import annotations

from collections.abc import AsyncIterator

import grpc
import grpc.aio
import pytest

from inference_perf.distributed.proto import distributed_pb2 as pb
from inference_perf.distributed.proto import distributed_pb2_grpc as pb_grpc


# Servicer used over loopback: echoes each control message's run_id, and acks an upload with the chunk id
# from its meta part and the number of data bytes it received.
class _EchoServicer(pb_grpc.DistributedLoadGenServicer):
    # Answers every WorkerMessage with a CoordinatorMessage carrying the same run_id.
    async def ControlStream(
        self,
        request_iterator: AsyncIterator[pb.WorkerMessage],
        context: grpc.aio.ServicerContext[pb.WorkerMessage, pb.CoordinatorMessage],
    ) -> AsyncIterator[pb.CoordinatorMessage]:
        async for message in request_iterator:
            yield pb.CoordinatorMessage(run_id=message.run_id)

    # Reads the whole upload, then returns one ack: chunk id from the meta part, byte total in error_message.
    async def UploadArtifactChunk(
        self,
        request_iterator: AsyncIterator[pb.ArtifactChunkUpload],
        context: grpc.aio.ServicerContext[pb.ArtifactChunkUpload, pb.ArtifactChunkAck],
    ) -> pb.ArtifactChunkAck:
        chunk_id = ""
        data_bytes = 0
        async for part in request_iterator:
            if part.WhichOneof("part") == "meta":
                chunk_id = part.meta.chunk_id
            else:
                data_bytes += len(part.data)
        return pb.ArtifactChunkAck(chunk_id=chunk_id, accepted=True, error_message=str(data_bytes))


# Yields two worker messages with run ids "first" and "second".
async def _two_worker_messages() -> AsyncIterator[pb.WorkerMessage]:
    yield pb.WorkerMessage(run_id="first")
    yield pb.WorkerMessage(run_id="second")


# Yields an upload of chunk "chunk-9": one meta part followed by two 3-byte data parts.
async def _one_chunk_upload() -> AsyncIterator[pb.ArtifactChunkUpload]:
    yield pb.ArtifactChunkUpload(meta=pb.ArtifactChunkMeta(chunk_id="chunk-9"))
    yield pb.ArtifactChunkUpload(data=b"abc")
    yield pb.ArtifactChunkUpload(data=b"def")


# Upload handler given to a servicer class that deliberately lacks ControlStream.
async def _ack_everything(
    self: pb_grpc.DistributedLoadGenServicer,
    request_iterator: AsyncIterator[pb.ArtifactChunkUpload],
    context: grpc.aio.ServicerContext[pb.ArtifactChunkUpload, pb.ArtifactChunkAck],
) -> pb.ArtifactChunkAck:
    return pb.ArtifactChunkAck(accepted=True)


# Walks every message and enum in the file descriptor of distributed.proto.
# Expects each message name to be a module class for that message, and each enum value to be a module constant
# equal to its number that the enum wrapper maps back to its name.
def test_pb2_module_exposes_every_message_and_enum_value() -> None:
    assert pb.DESCRIPTOR.package == "inference_perf.distributed.v1"
    assert len(pb.DESCRIPTOR.message_types_by_name) > 0
    for name, descriptor in pb.DESCRIPTOR.message_types_by_name.items():
        assert getattr(pb, name).DESCRIPTOR.full_name == descriptor.full_name

    assert set(pb.DESCRIPTOR.enum_types_by_name) == {"StageKind", "StopReason"}
    for enum_name, enum in pb.DESCRIPTOR.enum_types_by_name.items():
        wrapper = getattr(pb, enum_name)
        for value in enum.values:
            assert getattr(pb, value.name) == value.number
            assert wrapper.Name(value.number) == value.name


# Serializes a WorkerMessage holding a heartbeat with one telemetry sample, and parses the bytes back.
# Expects scalar fields, the payload oneof, the repeated nested message and an enum field to survive.
def test_pb2_messages_round_trip_through_bytes() -> None:
    message = pb.WorkerMessage(
        run_id="run-1",
        worker_rank=3,
        heartbeat=pb.Heartbeat(seq=7, telemetry_samples=[pb.TelemetrySample(sent_index=5, has_sent_index=True)]),
    )
    parsed = pb.WorkerMessage.FromString(message.SerializeToString())
    assert parsed.WhichOneof("payload") == "heartbeat"
    assert (parsed.run_id, parsed.worker_rank, parsed.heartbeat.seq) == ("run-1", 3, 7)
    assert [(sample.sent_index, sample.has_sent_index) for sample in parsed.heartbeat.telemetry_samples] == [(5, True)]

    stop = pb.StopStage.FromString(pb.StopStage(reason=pb.STOP_REASON_STOP_CONDITION).SerializeToString())
    assert stop.reason == pb.STOP_REASON_STOP_CONDITION == 3


# Compares the hand-written bindings against the DistributedLoadGen service descriptor.
# Expects the same service name, and the servicer and stub to define exactly the RPCs distributed.proto declares.
def test_grpc_bindings_name_every_rpc_in_the_service_descriptor() -> None:
    service = pb.DESCRIPTOR.services_by_name["DistributedLoadGen"]
    rpc_names = {method.name for method in service.methods}
    assert pb_grpc.SERVICE_NAME == service.full_name
    assert pb_grpc.DistributedLoadGenServicer.__abstractmethods__ == rpc_names
    for rpc_name in rpc_names:
        assert callable(getattr(pb_grpc.DistributedLoadGenStub, rpc_name))


# Starts a real asyncio gRPC server on an ephemeral localhost port with the echo servicer, then calls both RPCs
# through the stub. Expects the two control messages echoed in order, and the upload acked with its chunk id and 6 bytes.
async def test_grpc_bindings_round_trip_over_loopback() -> None:
    server = grpc.aio.server()
    pb_grpc.add_DistributedLoadGenServicer_to_server(_EchoServicer(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    try:
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
            stub = pb_grpc.DistributedLoadGenStub(channel)

            echoed = [reply.run_id async for reply in stub.ControlStream(_two_worker_messages())]
            assert echoed == ["first", "second"]

            ack = await stub.UploadArtifactChunk(_one_chunk_upload())
            assert (ack.chunk_id, ack.accepted, ack.error_message) == ("chunk-9", True, "6")
    finally:
        await server.stop(grace=None)


# Builds a servicer class that implements UploadArtifactChunk but not ControlStream, and instantiates it.
# Expects TypeError naming the missing RPC, so a servicer that lacks an RPC cannot be registered.
def test_servicer_missing_an_rpc_cannot_be_instantiated() -> None:
    partial_servicer_class = type(
        "PartialServicer", (pb_grpc.DistributedLoadGenServicer,), {"UploadArtifactChunk": _ack_everything}
    )
    with pytest.raises(TypeError, match="ControlStream"):
        partial_servicer_class()
