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
"""Unit tests for the response parsers reporting the server's request ID to the watching task."""

import asyncio
from typing import AsyncGenerator, Callable, List, Mapping, Optional
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest

from inference_perf.apis import InferenceAPIData
from inference_perf.apis.anthropic_messages import AnthropicMessagesAPIData
from inference_perf.apis.audio import AudioTranscriptionAPIData
from inference_perf.apis.chat import ChatCompletionAPIData, ChatMessage
from inference_perf.apis.completion import CompletionAPIData
from inference_perf.apis.embeddings import EmbeddingsAPIData
from inference_perf.apis.ollama import OllamaChatAPIData
from inference_perf.apis.pooling import PoolingAPIData
from inference_perf.apis.request_phase import notify_server_request_id, server_request_id_of, watch_server_request_id
from inference_perf.apis.rerank import RerankAPIData
from inference_perf.apis.response_errors import InBandError
from inference_perf.apis.responses import ResponsesAPIData
from inference_perf.apis.sglang_generate import SGLangGenerateAPIData
from inference_perf.apis.streaming_parser import StreamInterruptedError, parse_ndjson_stream, parse_sse_stream
from inference_perf.apis.tgi_generate import TGIGenerateAPIData
from inference_perf.apis.vllm_generate import VLLMGenerateAPIData
from inference_perf.apis.vllm_generative_scoring import VLLMGenerativeScoringAPIData
from inference_perf.payloads.audio.spec.synthetic import SyntheticAudioSpec

ID_FRAME = b'data: {"id": "cmpl-1", "choices": [{"text": "hi"}]}\n\n'


# A response whose body arrives as the given frames, one per read, then raises `error` if given.
def _response(frames: List[bytes], error: Optional[Exception] = None) -> Mock:
    # Yields each frame in turn, as aiohttp's StreamReader.iter_any would, then raises `error`.
    async def iter_any() -> AsyncGenerator[bytes, None]:
        for frame in frames:
            yield frame
        if error is not None:
            raise error

    response = Mock()
    response.content.iter_any = iter_any
    return response


# The text of a completion chunk, e.g. {"choices": [{"text": "hi"}]} -> "hi".
def _text(data: Mapping[str, object]) -> Optional[str]:
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        text = choices[0].get("text")
        return text if isinstance(text, str) else None
    return None


# Parses the SSE frames while watching for the server's ID. Returns every ID reported.
async def _ids_reported(frames: List[bytes]) -> List[str]:
    seen: List[str] = []
    with watch_server_request_id(seen.append):
        await parse_sse_stream(_response(frames), _text)
    return seen


# Chunks with id "cmpl-1", then "cmpl-2", then [DONE]. Expects only "cmpl-1" reported, once.
async def test_first_id_is_reported_once() -> None:
    frames = [ID_FRAME, b'data: {"id": "cmpl-2", "choices": [{"text": "!"}]}\n\n', b"data: [DONE]\n\n"]
    assert await _ids_reported(frames) == ["cmpl-1"]


# A comment-only event, a malformed JSON event, or a chunk without an id, then a chunk with
# id "cmpl-1". Expects "cmpl-1" reported.
@pytest.mark.parametrize(
    "first",
    [
        pytest.param(b": keepalive\n\n", id="comment-only"),
        pytest.param(b"data: {not json\n\n", id="malformed-json"),
        pytest.param(b'data: {"choices": [{"text": "he"}]}\n\n', id="no-id"),
    ],
)
async def test_id_read_past_an_event_without_one(first: bytes) -> None:
    assert await _ids_reported([first, ID_FRAME]) == ["cmpl-1"]


# Anthropic's message_start ({"message": {"id": "msg_1"}}), SGLang's ({"meta_info": {"id": "sg-1"}})
# and the Responses API's response.created ({"response": {"id": "resp_1"}}). Expects each nested ID reported.
@pytest.mark.parametrize(
    "frame, expected",
    [
        (b'data: {"type": "message_start", "message": {"id": "msg_1", "content": []}}\n\n', "msg_1"),
        (b'data: {"text": "hi", "meta_info": {"id": "sg-1"}}\n\n', "sg-1"),
        (b'data: {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}}\n\n', "resp_1"),
    ],
)
async def test_nested_id_is_reported(frame: bytes, expected: str) -> None:
    assert await _ids_reported([frame]) == [expected]


# Top-level id 42 gives "42" and " a " gives " a ". Id true, "  ", null or a list gives None, as
# does a body that is not an object, or a nested holder that is not an object.
@pytest.mark.parametrize(
    "data, expected",
    [
        ({"id": 42}, "42"),
        ({"id": " a "}, " a "),
        ({"id": True}, None),
        ({"id": "  "}, None),
        ({"id": None}, None),
        ({"id": ["x"]}, None),
        (["x"], None),
        ({"message": "msg_1"}, None),
    ],
)
def test_id_kept_only_when_a_string_or_number(data: object, expected: Optional[str]) -> None:
    assert server_request_id_of(data) == expected


# A body with a top-level request_id "generate-tokens-1" and no id, as vllm_generate's test bodies carry
# it. Expects None.
def test_request_id_field_is_not_read() -> None:
    assert server_request_id_of({"request_id": "generate-tokens-1", "usage": None}) is None


# Top-level id "cmpl-1" and message.id "msg_1" in one frame. Expects the top-level "cmpl-1".
def test_top_level_id_comes_first() -> None:
    assert server_request_id_of({"id": "cmpl-1", "message": {"id": "msg_1"}}) == "cmpl-1"


# A chunk with id "cmpl-1", then an OpenAI error object. Expects InBandError raised, with
# "cmpl-1" already reported.
async def test_id_reported_before_an_in_band_error() -> None:
    seen: List[str] = []
    frames = [ID_FRAME, b'data: {"error": {"message": "boom", "code": 500}}\n\n']
    with watch_server_request_id(seen.append), pytest.raises(InBandError):
        await parse_sse_stream(_response(frames), _text)
    assert seen == ["cmpl-1"]


# A first frame that is an error object with id "cmpl-err". Expects InBandError raised, with
# "cmpl-err" reported.
async def test_id_reported_from_the_error_frame_itself() -> None:
    seen: List[str] = []
    frames = [b'data: {"id": "cmpl-err", "error": {"message": "boom", "code": 500}}\n\n']
    with watch_server_request_id(seen.append), pytest.raises(InBandError):
        await parse_sse_stream(_response(frames), _text)
    assert seen == ["cmpl-err"]


# A chunk with id "cmpl-1", then a dropped connection. Expects StreamInterruptedError raised,
# with "cmpl-1" already reported.
async def test_id_reported_before_the_stream_breaks() -> None:
    seen: List[str] = []
    response = _response([ID_FRAME], aiohttp.ClientPayloadError("Response payload is not completed"))
    with watch_server_request_id(seen.append), pytest.raises(StreamInterruptedError):
        await parse_sse_stream(response, _text)
    assert seen == ["cmpl-1"]


# NDJSON lines with id "nd-1", then id "nd-2". Expects "nd-1" reported.
async def test_id_reported_from_ndjson() -> None:
    seen: List[str] = []
    body = b'{"id": "nd-1", "choices": [{"text": "a"}]}\n{"id": "nd-2", "choices": [{"text": "b"}]}\n'
    with watch_server_request_id(seen.append):
        await parse_ndjson_stream(_response([body]), _text)
    assert seen == ["nd-1"]


# Watcher a, then watcher b inside it. Expects "1" to reach b, "2" (after b's block) to reach a,
# and "3" (after both blocks) to reach neither.
def test_watcher_is_restored_when_its_block_ends() -> None:
    a: List[str] = []
    b: List[str] = []
    with watch_server_request_id(a.append):
        with watch_server_request_id(b.append):
            notify_server_request_id("1")
        notify_server_request_id("2")
    notify_server_request_id("3")
    assert (a, b) == (["2"], ["1"])


# Two tasks each watch for their own ID and parse a stream carrying "cmpl-a" or "cmpl-b",
# both watching before either parses and until both have parsed. Expects each to see only its own ID.
async def test_a_watcher_sees_only_its_own_task() -> None:
    seen: dict[str, List[str]] = {"a": [], "b": []}
    both_watching = asyncio.Barrier(2)
    both_parsed = asyncio.Barrier(2)

    # Watches, waits until the other task watches too, parses a stream carrying cmpl-<name>, then keeps
    # watching until the other task has parsed too.
    async def send(name: str) -> None:
        with watch_server_request_id(seen[name].append):
            await both_watching.wait()
            await parse_sse_stream(_response([f'data: {{"id": "cmpl-{name}"}}\n\n'.encode()]), _text)
            await both_parsed.wait()

    await asyncio.gather(asyncio.create_task(send("a")), asyncio.create_task(send("b")))
    assert seen == {"a": ["cmpl-a"], "b": ["cmpl-b"]}


# Each API module's unary process_response, given the JSON body {"id": "srv-1"}. Expects each to
# report "srv-1".
@pytest.mark.parametrize(
    "make_data",
    [
        pytest.param(lambda: ChatCompletionAPIData(messages=[ChatMessage(role="user", content="hi")]), id="chat"),
        pytest.param(lambda: CompletionAPIData(prompt="hi"), id="completion"),
        pytest.param(lambda: AnthropicMessagesAPIData(messages=[ChatMessage(role="user", content="hi")]), id="anthropic"),
        pytest.param(lambda: ResponsesAPIData(messages=[ChatMessage(role="user", content="hi")]), id="responses"),
        pytest.param(lambda: SGLangGenerateAPIData(prompt="hi"), id="sglang-generate"),
        pytest.param(lambda: TGIGenerateAPIData(prompt="hi"), id="tgi-generate"),
        pytest.param(lambda: VLLMGenerateAPIData(token_ids=[1, 2]), id="vllm-generate"),
        pytest.param(lambda: OllamaChatAPIData(messages=[ChatMessage(role="user", content="hi")]), id="ollama"),
        pytest.param(lambda: EmbeddingsAPIData(input="hi"), id="embeddings"),
        pytest.param(lambda: PoolingAPIData(input="hi"), id="pooling"),
        pytest.param(lambda: RerankAPIData(query="q", documents=["d"]), id="rerank"),
        pytest.param(
            lambda: VLLMGenerativeScoringAPIData(query="q", items=["i"], label_token_ids=[1]), id="generative-scoring"
        ),
        pytest.param(
            lambda: AudioTranscriptionAPIData(audio=SyntheticAudioSpec(duration=0.5, insertion_point=0.0)), id="audio"
        ),
    ],
)
async def test_unary_body_id_is_reported(make_data: Callable[[], InferenceAPIData]) -> None:
    response = Mock()
    response.json = AsyncMock(return_value={"id": "srv-1"})
    seen: List[str] = []
    with watch_server_request_id(seen.append):
        try:
            await make_data().process_response(response, Mock(streaming=False), Mock())
        except Exception:
            # The body is not a valid response for most APIs; only the report before that matters.
            pass
    assert seen == ["srv-1"]
