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
"""Unit tests for the audio transcription and translation API classes."""

import io
import json
import wave
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from inference_perf.apis import (
    AudioTranscriptionAPIData,
    AudioTranslationAPIData,
    MultipartFile,
    RequestLifecycleMetric,
    UnaryResponseMetrics,
)
from inference_perf.apis.response_errors import InBandError
from inference_perf.config import APIConfig, APIType
from inference_perf.mediagen.audio import materialize_audio
from inference_perf.payloads import LocalFileAudioSpec, SyntheticAudioSpec
from inference_perf.reportgen.base import compute_request_latency_metrics, summarize_requests

_TRANSCRIPTION_CONFIG = APIConfig(type=APIType.AudioTranscription)
_TRANSLATION_CONFIG = APIConfig(type=APIType.AudioTranslation)


# Returns a mock tokenizer that counts whitespace-delimited words (0 for empty text).
def _make_tokenizer() -> MagicMock:
    tok = MagicMock()
    tok.count_tokens = lambda text, **kw: len(text.split()) if text else 0
    return tok


# Returns a mock ClientResponse whose json() yields body.
def _make_response(body: dict[str, object]) -> MagicMock:
    response = MagicMock()
    response.json = AsyncMock(return_value=body)
    return response


# AudioTranscriptionAPIData reports type audio_transcription and route /v1/audio/transcriptions.
def test_audio_transcription_type_and_route() -> None:
    data = AudioTranscriptionAPIData(audio=SyntheticAudioSpec(duration=2.0, insertion_point=0.0))
    assert data.get_api_type() == APIType.AudioTranscription
    assert data.get_route() == "/v1/audio/transcriptions"


# AudioTranslationAPIData reports type audio_translation and route /v1/audio/translations.
def test_audio_translation_type_and_route() -> None:
    data = AudioTranslationAPIData(audio=SyntheticAudioSpec(duration=2.0, insertion_point=0.0))
    assert data.get_api_type() == APIType.AudioTranslation
    assert data.get_route() == "/v1/audio/translations"


# to_request_body sends only the model form field; generation flags and binary audio bytes are omitted.
async def test_audio_request_body_contains_only_model() -> None:
    data = AudioTranscriptionAPIData(audio=SyntheticAudioSpec(duration=1.5, insertion_point=0.0))
    body = await data.to_request_body("openai/whisper-large-v3", 128, True, False)
    assert body == {"model": "openai/whisper-large-v3"}


# to_multipart_files emits one valid 16 kHz mono WAV MultipartFile and records realized_audio metrics.
def test_audio_to_multipart_files_emits_valid_wav_and_metrics() -> None:
    data = AudioTranscriptionAPIData(audio=SyntheticAudioSpec(duration=0.5, insertion_point=0.0))
    files = data.to_multipart_files()

    assert len(files) == 1
    part = files[0]
    assert isinstance(part, MultipartFile)
    assert part.field == "file"
    assert part.filename == "audio.wav"
    assert part.content_type == "audio/wav"

    with wave.open(io.BytesIO(part.content), "rb") as reader:
        assert reader.getnchannels() == 1
        assert reader.getsampwidth() == 2
        assert reader.getframerate() == 16000
        assert reader.getnframes() == 8000

    assert data.realized_audio is not None
    assert data.realized_audio.count == 1
    assert data.realized_audio.instances[0].seconds == 0.5
    assert data.realized_audio.instances[0].bytes == len(part.content)


# materialize_audio raises TypeError for AudioSpec subclasses that are not yet wired (e.g. LocalFileAudioSpec).
def test_materialize_audio_rejects_unwired_spec() -> None:
    with pytest.raises(TypeError, match="Unwired AudioSpec subclass: LocalFileAudioSpec"):
        materialize_audio(LocalFileAudioSpec(path="/tmp/sample.wav", duration=1.0, insertion_point=0.0))


# A standard {"text": "hello world"} response with no usage counts output tokens client-side and sets input_tokens=0.
async def test_audio_process_response_counts_output_tokens_and_records_audio_metrics() -> None:
    data = AudioTranscriptionAPIData(audio=SyntheticAudioSpec(duration=2.0, insertion_point=0.0))
    files = data.to_multipart_files()
    info = await data.process_response(
        _make_response({"text": "hello world today"}),
        _TRANSCRIPTION_CONFIG,
        _make_tokenizer(),
        lora_adapter="whisper-lora",
    )

    assert info.request_metrics.text.input_tokens == 0
    assert info.request_metrics.audio is not None
    assert info.request_metrics.audio.count == 1
    assert info.request_metrics.audio.instances[0].seconds == 2.0
    assert info.request_metrics.audio.instances[0].bytes == len(files[0].content)
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == 3
    assert info.response_metrics.server_usage is None
    assert info.lora_adapter == "whisper-lora"


# An empty transcript {"text": ""} is valid for silent audio and succeeds with 0 output tokens.
async def test_audio_process_response_accepts_empty_transcript() -> None:
    data = AudioTranscriptionAPIData(audio=SyntheticAudioSpec(duration=1.0, insertion_point=0.0))
    info = await data.process_response(_make_response({"text": ""}), _TRANSCRIPTION_CONFIG, _make_tokenizer())

    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == 0
    assert info.request_metrics.audio is not None
    assert info.request_metrics.audio.instances[0].seconds == 1.0


# Token usage with input_tokens sets request_metrics.text.input_tokens and preserves server_usage.
async def test_audio_process_response_reads_input_tokens_usage() -> None:
    usage: dict[str, object] = {"type": "tokens", "input_tokens": 84, "output_tokens": 2, "total_tokens": 86}
    data = AudioTranslationAPIData(audio=SyntheticAudioSpec(duration=1.0, insertion_point=0.0))
    info = await data.process_response(
        _make_response({"text": "translated text", "usage": usage}),
        _TRANSLATION_CONFIG,
        _make_tokenizer(),
    )

    assert info.request_metrics.text.input_tokens == 84
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == 2
    assert info.response_metrics.server_usage == usage


# OpenAI-style prompt_tokens usage sets request_metrics.text.input_tokens.
async def test_audio_process_response_reads_prompt_tokens_usage() -> None:
    usage: dict[str, object] = {"prompt_tokens": 42, "completion_tokens": 4}
    data = AudioTranscriptionAPIData(audio=SyntheticAudioSpec(duration=1.0, insertion_point=0.0))
    info = await data.process_response(
        _make_response({"text": "a b c d", "usage": usage}),
        _TRANSCRIPTION_CONFIG,
        _make_tokenizer(),
    )

    assert info.request_metrics.text.input_tokens == 42
    assert info.response_metrics is not None
    assert info.response_metrics.server_usage == usage


# Duration-only usage or boolean token counts do not fabricate integer input_tokens.
async def test_audio_process_response_ignores_non_int_and_bool_usage_fields() -> None:
    data = AudioTranscriptionAPIData(audio=SyntheticAudioSpec(duration=1.0, insertion_point=0.0))
    duration_info = await data.process_response(
        _make_response({"text": "ok", "usage": {"type": "duration", "seconds": 5}}),
        _TRANSCRIPTION_CONFIG,
        _make_tokenizer(),
    )
    assert duration_info.request_metrics.text.input_tokens == 0

    bool_info = await data.process_response(
        _make_response({"text": "ok", "usage": {"prompt_tokens": True, "input_tokens": False}}),
        _TRANSCRIPTION_CONFIG,
        _make_tokenizer(),
    )
    assert bool_info.request_metrics.text.input_tokens == 0


# A 200 body carrying a top-level error object raises InBandError with the serialized JSON body.
async def test_audio_process_response_raises_on_in_band_error() -> None:
    body: dict[str, object] = {"error": {"message": "invalid audio format", "type": "invalid_request_error", "code": 400}}
    with pytest.raises(InBandError) as raised:
        await AudioTranscriptionAPIData(audio=SyntheticAudioSpec(duration=1.0, insertion_point=0.0)).process_response(
            _make_response(body), _TRANSCRIPTION_CONFIG, _make_tokenizer()
        )
    assert json.loads(str(raised.value)) == body


# A 200 body missing the required text field or setting text to null fails Pydantic validation.
@pytest.mark.parametrize("bad_body", [{}, {"text": None}])
async def test_audio_process_response_rejects_missing_or_null_text(bad_body: dict[str, object]) -> None:
    data = AudioTranscriptionAPIData(audio=SyntheticAudioSpec(duration=1.0, insertion_point=0.0))
    with pytest.raises(ValidationError):
        await data.process_response(_make_response(bad_body), _TRANSCRIPTION_CONFIG, _make_tokenizer())


# Non-streaming audio responses leave TTFT/TPOT/ITL unset and report audio throughput and seconds in summaries.
async def test_audio_metrics_flow_into_latency_and_stage_summary() -> None:
    data = AudioTranscriptionAPIData(audio=SyntheticAudioSpec(duration=2.5, insertion_point=0.0))
    data.to_multipart_files()
    info = await data.process_response(_make_response({"text": "hello world"}), _TRANSCRIPTION_CONFIG, _make_tokenizer())

    metric = RequestLifecycleMetric(
        scheduled_time=0.0,
        start_time=1.0,
        end_time=1.5,
        request_data='{"model": "whisper"}',
        info=info,
        error=None,
    )
    latency = compute_request_latency_metrics(metric)
    assert latency["request_latency"] == 0.5
    assert latency["time_to_first_token"] is None
    assert latency["time_per_output_token"] is None
    assert latency["inter_token_latency"] is None

    summary = summarize_requests([metric], percentiles=[50.0, 99.0], stage_rate=2.0)
    assert summary is not None
    assert summary.successes["throughput"]["audios_per_sec"] == pytest.approx(2.0)
    assert summary.successes["audio"]["seconds"]["mean"] == pytest.approx(2.5)
