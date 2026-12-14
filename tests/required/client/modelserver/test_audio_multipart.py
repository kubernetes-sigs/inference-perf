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
"""Loopback HTTP tests for multipart audio uploads and retries in openAIModelServerClientSession."""

import io
import json
import wave
from dataclasses import dataclass
from types import TracebackType
from typing import Optional, Type, Union
from unittest.mock import AsyncMock, MagicMock

import aiohttp
from aiohttp import web
from aiohttp.client_reqrep import ConnectionKey

from inference_perf.apis import AudioTranscriptionAPIData, AudioTranslationAPIData
from inference_perf.client.modelserver.openai_client import openAIModelServerClientSession
from inference_perf.config import APIConfig, APIType
from inference_perf.payloads import SyntheticAudioSpec


@dataclass(frozen=True)
class _ReceivedUpload:
    route: str
    content_type: str
    authorization: Optional[str]
    custom_header: Optional[str]
    model: str
    filename: str
    file_content_type: str
    file_bytes: bytes


class _FakeAudioServer:
    """In-process aiohttp server accepting multipart POST /v1/audio/transcriptions and /v1/audio/translations."""

    # Starts with empty recorded uploads and returns transcript_text for every valid multipart upload.
    def __init__(self, transcript_text: str = "hello from fake whisper") -> None:
        self.transcript_text = transcript_text
        self.uploads: list[_ReceivedUpload] = []
        self._runner: Optional[web.AppRunner] = None
        self.port = 0

    # Base URL http://127.0.0.1:<port> once entered.
    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    # Binds an ephemeral local port serving both OpenAI audio routes.
    async def __aenter__(self) -> "_FakeAudioServer":
        app = web.Application()
        app.router.add_post("/v1/audio/transcriptions", self._handle)
        app.router.add_post("/v1/audio/translations", self._handle)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = self._runner.addresses[0][1]
        return self

    # Stops the local HTTP server.
    async def __aexit__(
        self, exc_type: Optional[Type[BaseException]], exc: Optional[BaseException], tb: Optional[TracebackType]
    ) -> None:
        if self._runner is not None:
            await self._runner.cleanup()

    # Parses multipart form fields and the uploaded file part, recording what arrived on the wire.
    async def _handle(self, request: web.Request) -> web.Response:
        form = await request.post()
        model = form.get("model")
        part = form.get("file")
        if not isinstance(model, str) or not isinstance(part, web.FileField):
            return web.json_response({"error": {"message": "expected multipart model and file"}}, status=400)
        content = part.file.read()
        self.uploads.append(
            _ReceivedUpload(
                route=request.path,
                content_type=request.headers.get("Content-Type", ""),
                authorization=request.headers.get("Authorization"),
                custom_header=request.headers.get("X-Custom-Test"),
                model=model,
                filename=part.filename,
                file_content_type=part.content_type,
                file_bytes=content,
            )
        )
        return web.json_response({"text": self.transcript_text})


# Builds a mock openAIModelServerClient wired to base_url with the given API type and retry count.
def _make_client(base_url: str, api_type: APIType, *, retries: int = 0) -> MagicMock:
    client = MagicMock()
    client.uri = base_url
    client.api_config = APIConfig(type=api_type, headers={"X-Custom-Test": "yes"})
    client.api_key = "test-audio-key"
    client.model_name = "openai/whisper-large-v3"
    client.max_completion_tokens = 128
    client.ignore_eos = True
    client.cert_path = None
    client.key_path = None
    client.timeout = 10.0
    client.max_tcp_connections = 10
    client.request_retries = retries
    client.request_retry_backoff_sec = 0.0
    client.tokenizer = MagicMock()
    client.tokenizer.count_tokens = lambda text, **kw: len(text.split()) if text else 0
    client.metrics_collector = MagicMock()
    return client


# Real HTTP multipart round trip to /v1/audio/transcriptions sends multipart/form-data WAV bytes and clean JSON metadata.
async def test_audio_transcription_multipart_round_trip() -> None:
    async with _FakeAudioServer("transcribed words here") as server:
        client = _make_client(server.base_url, APIType.AudioTranscription)
        data = AudioTranscriptionAPIData(audio=SyntheticAudioSpec(duration=0.25, insertion_point=0.0))

        session = openAIModelServerClientSession(client)
        try:
            await session.process_request(data, stage_id=0, scheduled_time=0.0)
        finally:
            await session.close()

        assert len(server.uploads) == 1
        upload = server.uploads[0]
        assert upload.route == "/v1/audio/transcriptions"
        assert upload.content_type.startswith("multipart/form-data;")
        assert upload.authorization == "Bearer test-audio-key"
        assert upload.custom_header == "yes"
        assert upload.model == "openai/whisper-large-v3"
        assert upload.filename == "audio.wav"
        assert upload.file_content_type == "audio/wav"

        with wave.open(io.BytesIO(upload.file_bytes), "rb") as reader:
            assert reader.getframerate() == 16000
            assert reader.getnframes() == 4000

        metric = client.metrics_collector.record_metric.call_args[0][0]
        assert metric.error is None
        assert json.loads(metric.request_data) == {"model": "openai/whisper-large-v3"}
        assert metric.info.request_metrics.audio.instances[0].seconds == 0.25
        assert metric.info.request_metrics.audio.instances[0].bytes == len(upload.file_bytes)
        assert metric.info.response_metrics.output_tokens == 3
        assert client.otel.trace_llm_request.call_args.kwargs["operation_name"] == "audio.transcriptions"
        otel_resp = client.otel.record_response_metrics.call_args.kwargs["response_info"]
        assert otel_resp["output_text"] == "transcribed words here"


# Real HTTP multipart round trip to /v1/audio/translations hits the translations route with operation_name audio.translations.
async def test_audio_translation_multipart_round_trip() -> None:
    async with _FakeAudioServer("english output") as server:
        client = _make_client(server.base_url, APIType.AudioTranslation)
        data = AudioTranslationAPIData(audio=SyntheticAudioSpec(duration=0.5, insertion_point=0.0))

        session = openAIModelServerClientSession(client)
        try:
            await session.process_request(data, stage_id=0, scheduled_time=0.0)
        finally:
            await session.close()

        assert len(server.uploads) == 1
        assert server.uploads[0].route == "/v1/audio/translations"
        assert client.otel.trace_llm_request.call_args.kwargs["operation_name"] == "audio.translations"
        metric = client.metrics_collector.record_metric.call_args[0][0]
        assert metric.error is None
        assert metric.info.response_metrics.output_tokens == 2


# A retry after a pre-header transport error rebuilds aiohttp.FormData so the retry delivers intact WAV bytes.
async def test_audio_multipart_rebuilds_form_data_on_retry() -> None:
    async with _FakeAudioServer("recovered transcript") as server:
        client = _make_client(server.base_url, APIType.AudioTranscription, retries=1)
        data = AudioTranscriptionAPIData(audio=SyntheticAudioSpec(duration=0.25, insertion_point=0.0))

        session = openAIModelServerClientSession(client)
        real_session = session.session
        real_post = real_session.post
        calls = 0

        # Fails the first attempt with a retryable ClientConnectorError, then delegates to the real HTTP post.
        def _flaky_post(
            url: str,
            *,
            headers: Optional[dict[str, str]] = None,
            data: Optional[Union[str, aiohttp.FormData]] = None,
        ) -> object:
            nonlocal calls
            calls += 1
            if calls == 1:
                conn_key = ConnectionKey("127.0.0.1", server.port, False, True, None, None, None)
                ctx = MagicMock()
                ctx.__aenter__ = AsyncMock(side_effect=aiohttp.ClientConnectorError(conn_key, OSError("reset")))
                ctx.__aexit__ = AsyncMock(return_value=None)
                return ctx
            return real_post(url, headers=headers, data=data)

        try:
            session.session = MagicMock()
            session.session.post = _flaky_post
            await session.process_request(data, stage_id=0, scheduled_time=0.0)
        finally:
            await real_session.close()

        assert calls == 2
        assert len(server.uploads) == 1
        assert server.uploads[0].model == "openai/whisper-large-v3"
        assert server.uploads[0].file_bytes.startswith(b"RIFF")

        metric = client.metrics_collector.record_metric.call_args[0][0]
        assert metric.error is None
        assert metric.info.retries_attempted == 1
        assert metric.info.retries_recovered is True
        assert metric.info.response_metrics.output_tokens == 2
