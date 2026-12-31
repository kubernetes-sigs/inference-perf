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
"""Validity rules for ``inference_perf.config.apis``."""

from argparse import ArgumentParser
from typing import Optional

import pytest
from pydantic import ValidationError

from inference_perf.config import (
    APIConfig,
    APIType,
    Config,
    EmbeddingsConfig,
    EmbeddingsEncodingFormat,
    VLLMGenerativeScoringConfig,
    ModelServerType,
    RerankConfig,
    ResponseFormat,
    ResponseFormatType,
    read_config,
)
from inference_perf.utils.cli_parser import add_global_args, add_pydantic_args, unflatten_dict


def test_api_config_defaults() -> None:
    cfg = APIConfig()
    assert cfg.type == APIType.Completion
    assert cfg.streaming is False
    assert cfg.response_format is None


# APIConfig() with no request_id_header_key defaults it to "x-request-id".
def test_api_config_request_id_header_key_defaults_to_x_request_id() -> None:
    assert APIConfig().request_id_header_key == "x-request-id"


# request_id_header_key "Authorization", "x-api-key", "x-access-token", "x-client-secret" or "Cookie"
# is rejected.
@pytest.mark.parametrize("key", ["Authorization", "x-api-key", "x-access-token", "x-client-secret", "Cookie"])
def test_api_config_request_id_header_key_rejects_credential_headers(key: str) -> None:
    with pytest.raises(ValidationError, match="looks like a credential header"):
        APIConfig(request_id_header_key=key)


# request_id_header_key "X-Session-Affinity", set explicitly, with session_token_header_key or
# session_id_header_key "x-session-affinity" is rejected.
@pytest.mark.parametrize("field", ["session_token_header_key", "session_id_header_key"])
def test_api_config_request_id_header_key_rejects_a_session_header(field: str) -> None:
    with pytest.raises(ValidationError, match=f"is also {field}"):
        APIConfig.model_validate({"request_id_header_key": "X-Session-Affinity", field: "x-session-affinity"})


# A config that leaves request_id_header_key unset and sends its session_token_header_key or
# session_id_header_key as "X-Request-Id" still loads, with request_id_header_key None.
@pytest.mark.parametrize("field", ["session_token_header_key", "session_id_header_key"])
def test_api_config_default_request_id_header_key_yields_to_a_session_header(field: str) -> None:
    assert APIConfig.model_validate({field: "X-Request-Id"}).request_id_header_key is None


# request_id_header_key set to "X-Request-Id", the default name, with session_token_header_key
# or session_id_header_key "x-request-id" also loads, with request_id_header_key None.
@pytest.mark.parametrize("field", ["session_token_header_key", "session_id_header_key"])
def test_api_config_default_name_set_explicitly_yields_to_a_session_header(field: str) -> None:
    cfg = APIConfig.model_validate({"request_id_header_key": "X-Request-Id", field: "x-request-id"})
    assert cfg.request_id_header_key is None


# request_id_header_key None or "" (with session_token_header_key "x-session-affinity" also set)
# passes validation and is kept as given.
@pytest.mark.parametrize("key", [None, ""])
def test_api_config_request_id_header_key_off_is_accepted_with_a_session_token_header(key: Optional[str]) -> None:
    assert APIConfig(request_id_header_key=key, session_token_header_key="x-session-affinity").request_id_header_key == key


# request_id_header_key "x-trace-id" with session_token_header_key "x-session-affinity" is accepted.
def test_api_config_request_id_header_key_accepts_other_headers() -> None:
    cfg = APIConfig(request_id_header_key="x-trace-id", session_token_header_key="x-session-affinity")
    assert cfg.request_id_header_key == "x-trace-id"


# A config that leaves request_id_header_key unset and names "X-Request-Id" as its slo_ttft_header,
# slo_tpot_header or slo_request_latency_header still loads, with request_id_header_key None.
@pytest.mark.parametrize("field", ["slo_ttft_header", "slo_tpot_header", "slo_request_latency_header"])
def test_api_config_default_request_id_header_key_yields_to_an_slo_header(field: str) -> None:
    assert APIConfig.model_validate({field: "X-Request-Id"}).request_id_header_key is None


# request_id_header_key "X-Slo-Ttft-Ms" (the default TTFT SLO header for slo_unit ms) or "x-deadline"
# with slo_request_latency_header "X-Deadline" is rejected, naming that SLO header.
@pytest.mark.parametrize(
    "fields, label",
    [
        ({"request_id_header_key": "X-Slo-Ttft-Ms"}, "TTFT"),
        ({"request_id_header_key": "x-deadline", "slo_request_latency_header": "X-Deadline"}, "request latency"),
    ],
)
def test_api_config_request_id_header_key_rejects_an_slo_header(fields: dict[str, str], label: str) -> None:
    with pytest.raises(ValidationError, match=f"is also the {label} SLO header"):
        APIConfig.model_validate(fields)


# A config that leaves request_id_header_key unset and sets api.headers X-Request-Id to "" or "  "
# still loads, with request_id_header_key None and that header kept.
@pytest.mark.parametrize("value", ["", "  "])
def test_api_config_default_request_id_header_key_yields_to_an_empty_api_header(value: str) -> None:
    cfg = APIConfig(headers={"X-Request-Id": value})
    assert cfg.request_id_header_key is None
    assert cfg.headers == {"X-Request-Id": value}


# request_id_header_key "x-trace-id" with api.headers X-Trace-Id "" or "  " is rejected.
@pytest.mark.parametrize("value", ["", "  "])
def test_api_config_rejects_an_empty_request_id_in_api_headers(value: str) -> None:
    with pytest.raises(ValidationError, match="api.headers X-Trace-Id: empty request ID"):
        APIConfig(request_id_header_key="x-trace-id", headers={"X-Trace-Id": value})


# api.headers X-Request-Id "" with request_id_header_key "" loads, with that header kept.
def test_api_config_accepts_an_empty_request_id_header_when_request_ids_are_off() -> None:
    assert APIConfig(request_id_header_key="", headers={"X-Request-Id": ""}).headers == {"X-Request-Id": ""}


def test_response_format_json_schema_is_default() -> None:
    fmt = ResponseFormat(json_schema={"type": "object"})
    assert fmt.type == ResponseFormatType.JSON_SCHEMA
    assert fmt.to_api_format() == {
        "type": "json_schema",
        "json_schema": {
            "name": "structured_output",
            "schema": {"type": "object"},
        },
    }


def test_response_format_custom_name_in_api_format() -> None:
    fmt = ResponseFormat(name="my_schema", json_schema={"type": "object"})
    assert fmt.to_api_format()["json_schema"]["name"] == "my_schema"


def test_response_format_json_object() -> None:
    fmt = ResponseFormat(type=ResponseFormatType.JSON_OBJECT)
    assert fmt.to_api_format() == {"type": "json_object"}


def test_embeddings_api_type_accepted() -> None:
    cfg = APIConfig(type=APIType.Embeddings)
    assert cfg.type == APIType.Embeddings
    assert cfg.streaming is False


def test_embeddings_rejects_streaming() -> None:
    with pytest.raises(ValidationError, match="streaming is not supported for the embeddings API"):
        APIConfig(type=APIType.Embeddings, streaming=True)


def test_embeddings_rejects_response_format() -> None:
    with pytest.raises(ValidationError, match="response_format is not supported for the embeddings API"):
        APIConfig(type=APIType.Embeddings, response_format=ResponseFormat(type=ResponseFormatType.JSON_OBJECT))


def test_embeddings_rejects_streaming_set_from_cli() -> None:
    # CLI overrides are merged into the config before validation, so the check
    # must also catch `--api.type embeddings --api.streaming true`.
    with pytest.raises(ValidationError, match="streaming is not supported for the embeddings API"):
        read_config(cli_overrides={"api": {"type": "embeddings", "streaming": True}})


def test_embeddings_config_defaults() -> None:
    cfg = EmbeddingsConfig()
    assert cfg.batch_size == 1
    assert cfg.dimensions is None
    assert cfg.encoding_format is None


def test_embeddings_config_read_from_cli() -> None:
    config = read_config(
        cli_overrides={"api": {"type": "embeddings", "embeddings": {"batch_size": 16, "encoding_format": "base64"}}}
    )
    assert config.api.embeddings == EmbeddingsConfig(batch_size=16, encoding_format=EmbeddingsEncodingFormat.BASE64)


@pytest.mark.parametrize("field", [{"batch_size": 0}, {"dimensions": 0}])
def test_embeddings_config_rejects_non_positive_values(field: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        EmbeddingsConfig(**field)


def test_embeddings_options_rejected_for_other_api_types() -> None:
    # Options that would be silently ignored are an error, like unknown keys.
    with pytest.raises(ValidationError, match="embeddings options are only valid when type is 'embeddings'"):
        APIConfig(type=APIType.Completion, embeddings=EmbeddingsConfig(batch_size=8))


def test_rerank_api_type_accepted() -> None:
    cfg = APIConfig(type=APIType.Rerank)
    assert cfg.type == APIType.Rerank
    assert cfg.streaming is False


def test_rerank_rejects_streaming() -> None:
    with pytest.raises(ValidationError, match="streaming is not supported for the rerank API"):
        APIConfig(type=APIType.Rerank, streaming=True)


def test_rerank_rejects_response_format() -> None:
    with pytest.raises(ValidationError, match="response_format is not supported for the rerank API"):
        APIConfig(type=APIType.Rerank, response_format=ResponseFormat(type=ResponseFormatType.JSON_OBJECT))


def test_rerank_rejects_streaming_set_from_cli() -> None:
    # CLI overrides are merged into the config before validation, so the check
    # must also catch `--api.type rerank --api.streaming true`.
    with pytest.raises(ValidationError, match="streaming is not supported for the rerank API"):
        read_config(cli_overrides={"api": {"type": "rerank", "streaming": True}})


# api.type vllm_generative_scoring with label token ids [9454] -> accepted, 10 items per request by default.
def test_generative_scoring_accepted_with_label_token_ids() -> None:
    cfg = APIConfig(
        type=APIType.VLLMGenerativeScoring, vllm_generative_scoring=VLLMGenerativeScoringConfig(label_token_ids=[9454])
    )
    assert cfg.vllm_generative_scoring is not None
    assert cfg.vllm_generative_scoring.item_count == 10


# api.type vllm_generative_scoring without options -> rejected: the route needs label_token_ids.
def test_generative_scoring_requires_its_options() -> None:
    with pytest.raises(ValidationError, match="vllm_generative_scoring.label_token_ids is required"):
        APIConfig(type=APIType.VLLMGenerativeScoring)


# vllm_generative_scoring options with api.type rerank -> rejected.
def test_generative_scoring_options_only_with_their_type() -> None:
    with pytest.raises(ValidationError, match="vllm_generative_scoring options are only valid"):
        APIConfig(type=APIType.Rerank, vllm_generative_scoring=VLLMGenerativeScoringConfig(label_token_ids=[1]))


# Empty label token ids, a negative id, or 0 items -> rejected.
@pytest.mark.parametrize(
    "options", [{"label_token_ids": []}, {"label_token_ids": [-1]}, {"label_token_ids": [1], "item_count": 0}]
)
def test_generative_scoring_options_are_validated(options: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        VLLMGenerativeScoringConfig.model_validate(options)


# api.type vllm_generative_scoring with streaming on -> rejected: the response is one body with no generated text.
def test_generative_scoring_rejects_streaming() -> None:
    with pytest.raises(ValidationError, match="streaming is not supported for the vllm_generative_scoring API"):
        APIConfig(
            type=APIType.VLLMGenerativeScoring,
            streaming=True,
            vllm_generative_scoring=VLLMGenerativeScoringConfig(label_token_ids=[1]),
        )


# api.type vllm_generative_scoring and its label token ids from the CLI -> both read.
def test_generative_scoring_read_from_cli() -> None:
    cfg = read_config(
        cli_overrides={
            "api": {"type": "vllm_generative_scoring", "vllm_generative_scoring": {"label_token_ids": [9454, 2753]}}
        }
    )
    assert cfg.api.vllm_generative_scoring is not None
    assert cfg.api.vllm_generative_scoring.label_token_ids == [9454, 2753]


# api.type pooling, unary -> accepted.
def test_pooling_api_type_accepted() -> None:
    cfg = APIConfig(type=APIType.Pooling)
    assert cfg.type == APIType.Pooling
    assert cfg.streaming is False


# api.type pooling with streaming on -> rejected: a pooling response is one body with no generated tokens.
def test_pooling_rejects_streaming() -> None:
    with pytest.raises(ValidationError, match="streaming is not supported for the pooling API"):
        APIConfig(type=APIType.Pooling, streaming=True)


# api.type pooling with a response_format -> rejected: nothing is generated to constrain.
def test_pooling_rejects_response_format() -> None:
    with pytest.raises(ValidationError, match="response_format is not supported for the pooling API"):
        APIConfig(type=APIType.Pooling, response_format=ResponseFormat(type=ResponseFormatType.JSON_OBJECT))


def test_rerank_config_defaults() -> None:
    cfg = RerankConfig()
    assert cfg.document_count == 10
    assert cfg.route == "/v1/rerank"
    assert cfg.query_field == "query"
    assert cfg.documents_field == "documents"
    assert cfg.top_n is None


def test_rerank_config_read_from_cli() -> None:
    config = read_config(
        cli_overrides={"api": {"type": "rerank", "rerank": {"document_count": 32, "route": "/rerank", "top_n": 5}}}
    )
    assert config.api.rerank == RerankConfig(document_count=32, route="/rerank", top_n=5)


def test_rerank_config_accepts_top_n_zero() -> None:
    # vLLM's rerank schema uses top_n=0 to mean "return all results".
    cfg = RerankConfig(top_n=0)
    assert cfg.top_n == 0


@pytest.mark.parametrize("field", [{"document_count": 0}, {"top_n": -1}])
def test_rerank_config_rejects_invalid_values(field: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        RerankConfig(**field)


def test_rerank_options_rejected_for_other_api_types() -> None:
    with pytest.raises(ValidationError, match="rerank options are only valid when type is 'rerank'"):
        APIConfig(type=APIType.Completion, rerank=RerankConfig(document_count=8))


def test_rerank_config_rejects_route_without_leading_slash() -> None:
    with pytest.raises(ValidationError, match="route must be non-empty and start with '/'"):
        RerankConfig(route="rerank")


def test_rerank_config_rejects_empty_field_names() -> None:
    with pytest.raises(ValidationError, match="query_field must not be empty"):
        RerankConfig(query_field="")
    with pytest.raises(ValidationError, match="documents_field must not be empty"):
        RerankConfig(documents_field="")


def test_rerank_config_rejects_matching_field_names() -> None:
    with pytest.raises(ValidationError, match="query_field and documents_field must differ"):
        RerankConfig(query_field="text", documents_field="text")


@pytest.mark.parametrize("field", ["query_field", "documents_field"])
@pytest.mark.parametrize("reserved", ["model", "top_n"])
def test_rerank_config_rejects_reserved_field_names(field: str, reserved: str) -> None:
    with pytest.raises(ValidationError, match="may not be 'model' or 'top_n'"):
        RerankConfig(**{field: reserved})


# sglang_generate with streaming on -> accepted: /generate streams.
def test_sglang_generate_accepts_streaming() -> None:
    cfg = APIConfig(type=APIType.SGLangGenerate, streaming=True)
    assert cfg.type == APIType.SGLangGenerate
    assert cfg.streaming is True


# sglang_generate with a response_format -> rejected: /generate takes structured output in sampling_params.
def test_sglang_generate_rejects_response_format() -> None:
    with pytest.raises(ValidationError, match="response_format is not supported for the sglang_generate API"):
        APIConfig(type=APIType.SGLangGenerate, response_format=ResponseFormat(type=ResponseFormatType.JSON_OBJECT))


# api.type sglang_generate from the CLI -> the enum member.
def test_sglang_generate_read_from_cli() -> None:
    cfg = read_config(cli_overrides={"api": {"type": "sglang_generate", "streaming": True}})
    assert cfg.api.type == APIType.SGLangGenerate


# tgi_generate with streaming on -> accepted: it streams from /generate_stream.
def test_tgi_generate_accepts_streaming() -> None:
    cfg = APIConfig(type=APIType.TGIGenerate, streaming=True)
    assert cfg.type == APIType.TGIGenerate
    assert cfg.streaming is True


# tgi_generate with a response_format -> rejected: TGI takes structured output as parameters.grammar.
def test_tgi_generate_rejects_response_format() -> None:
    with pytest.raises(ValidationError, match="response_format is not supported for the tgi_generate API"):
        APIConfig(type=APIType.TGIGenerate, response_format=ResponseFormat(type=ResponseFormatType.JSON_OBJECT))


# api.type tgi_generate from the CLI -> the enum member.
def test_tgi_generate_read_from_cli() -> None:
    cfg = read_config(cli_overrides={"api": {"type": "tgi_generate", "streaming": True}})
    assert cfg.api.type == APIType.TGIGenerate


# Streaming chat and streaming completion both accept return_token_ids. It is off by default.
@pytest.mark.parametrize("api_type", [APIType.Chat, APIType.Completion])
def test_return_token_ids_accepted_for_streaming_chat_and_completion(api_type: APIType) -> None:
    assert APIConfig().return_token_ids is False
    assert APIConfig(type=api_type, streaming=True, return_token_ids=True).return_token_ids is True


# return_token_ids on a chat config without streaming is rejected: a unary
# response has no token timeline to build.
def test_return_token_ids_requires_streaming() -> None:
    with pytest.raises(ValidationError, match="return_token_ids requires streaming"):
        APIConfig(type=APIType.Chat, streaming=False, return_token_ids=True)


# return_token_ids on a streaming Anthropic Messages config is rejected: that API returns no ids.
def test_return_token_ids_rejected_for_anthropic_messages() -> None:
    with pytest.raises(ValidationError, match="return_token_ids is not supported for the anthropic_messages API"):
        APIConfig(type=APIType.AnthropicMessages, streaming=True, return_token_ids=True)


# ollama_generate and ollama_chat with streaming on -> accepted: both routes stream NDJSON.
@pytest.mark.parametrize("api_type", [APIType.OllamaGenerate, APIType.OllamaChat])
def test_ollama_types_accept_streaming(api_type: APIType) -> None:
    cfg = APIConfig(type=api_type, streaming=True)
    assert cfg.streaming is True


# ollama_generate or ollama_chat with a response_format -> rejected: Ollama takes structured output as format.
@pytest.mark.parametrize("api_type", [APIType.OllamaGenerate, APIType.OllamaChat])
def test_ollama_types_reject_response_format(api_type: APIType) -> None:
    with pytest.raises(ValidationError, match=f"response_format is not supported for the {api_type.value} API"):
        APIConfig(type=api_type, response_format=ResponseFormat(type=ResponseFormatType.JSON_OBJECT))


# api.type ollama_chat and server.type ollama from the CLI -> the enum members.
def test_ollama_read_from_cli() -> None:
    cfg = read_config(
        cli_overrides={"api": {"type": "ollama_chat"}, "server": {"type": "ollama", "base_url": "http://localhost:11434"}}
    )
    assert cfg.api.type == APIType.OllamaChat
    assert cfg.server is not None and cfg.server.type == ModelServerType.OLLAMA


# audio_transcription and audio_translation parse from CLI overrides and default to streaming=False.
@pytest.mark.parametrize(
    ("raw_type", "expected"),
    [
        ("audio_transcription", APIType.AudioTranscription),
        ("audio_translation", APIType.AudioTranslation),
    ],
)
def test_audio_api_types_read_from_cli(raw_type: str, expected: APIType) -> None:
    cfg = read_config(cli_overrides={"api": {"type": raw_type}})
    assert cfg.api.type == expected
    assert cfg.api.streaming is False


# streaming=True is rejected on both audio endpoints in v1.
@pytest.mark.parametrize("api_type", [APIType.AudioTranscription, APIType.AudioTranslation])
def test_audio_api_rejects_streaming(api_type: APIType) -> None:
    with pytest.raises(ValidationError, match=f"streaming is not supported for the {api_type.value} API"):
        APIConfig(type=api_type, streaming=True)


# response_format (JSON schema object) is rejected on both audio endpoints.
@pytest.mark.parametrize("api_type", [APIType.AudioTranscription, APIType.AudioTranslation])
def test_audio_api_rejects_response_format(api_type: APIType) -> None:
    with pytest.raises(ValidationError, match=f"response_format is not supported for the {api_type.value} API"):
        APIConfig(type=api_type, response_format=ResponseFormat(type=ResponseFormatType.JSON_OBJECT))


# return_token_ids=True is rejected on both audio endpoints.
@pytest.mark.parametrize("api_type", [APIType.AudioTranscription, APIType.AudioTranslation])
def test_audio_api_rejects_return_token_ids(api_type: APIType) -> None:
    with pytest.raises(ValidationError, match=f"return_token_ids is not supported for the {api_type.value} API"):
        APIConfig(type=api_type, return_token_ids=True)


# vllm_generate with a response_format -> rejected: the route has no such field and would ignore it.
def test_vllm_generate_rejects_response_format() -> None:
    with pytest.raises(ValidationError, match="response_format is not supported for the vllm_generate API"):
        APIConfig(type=APIType.VLLMGenerate, response_format=ResponseFormat(type=ResponseFormatType.JSON_OBJECT))


# vllm_generate with return_token_ids -> rejected: every response of the route is token ids already, and
# the route's own return_token_ids asks for the prompt's ids.
def test_vllm_generate_rejects_return_token_ids() -> None:
    with pytest.raises(ValidationError, match="return_token_ids is not supported for the vllm_generate API"):
        APIConfig(type=APIType.VLLMGenerate, streaming=True, return_token_ids=True)


# api.type vllm_generate with streaming on, from the CLI -> the enum member, streaming accepted.
def test_vllm_generate_read_from_cli() -> None:
    cfg = read_config(cli_overrides={"api": {"type": "vllm_generate", "streaming": True}})
    assert cfg.api.type == APIType.VLLMGenerate
    assert cfg.api.streaming is True


# api.type vllm_generative_scoring with a response_format -> rejected, as for embeddings and rerank.
def test_vllm_generative_scoring_rejects_response_format() -> None:
    with pytest.raises(ValidationError, match="response_format is not supported for the vllm_generative_scoring API"):
        APIConfig(
            type=APIType.VLLMGenerativeScoring,
            response_format=ResponseFormat(type=ResponseFormatType.JSON_OBJECT),
            vllm_generative_scoring=VLLMGenerativeScoringConfig(label_token_ids=[1]),
        )


# The lower bounds: label token id 0 and 1 item -> accepted.
def test_vllm_generative_scoring_lower_bounds_are_accepted() -> None:
    options = VLLMGenerativeScoringConfig(label_token_ids=[0], item_count=1)
    assert options.label_token_ids == [0]
    assert options.item_count == 1


# argv as main_cli parses it: --api.type and --api.vllm_generative_scoring.label_token_ids '[9454, 2753]' (a JSON flag)
# and --api.vllm_generative_scoring.item_count 4 -> the type, both ids and 4 items.
def test_vllm_generative_scoring_read_from_cli_argv() -> None:
    parser = ArgumentParser()
    base_args = add_global_args(parser)
    add_pydantic_args(parser, Config)
    args = parser.parse_args(
        [
            "--api.type",
            "vllm_generative_scoring",
            "--api.vllm_generative_scoring.label_token_ids",
            "[9454, 2753]",
            "--api.vllm_generative_scoring.item_count",
            "4",
        ]
    )
    cfg = read_config(args.config_file, unflatten_dict({k: v for k, v in vars(args).items() if k not in base_args}))

    assert cfg.api.type == APIType.VLLMGenerativeScoring
    assert cfg.api.vllm_generative_scoring is not None
    assert cfg.api.vllm_generative_scoring.label_token_ids == [9454, 2753]
    assert cfg.api.vllm_generative_scoring.item_count == 4


# A bad SLO value in api.headers, under a default name (x-slo-*-<slo_unit>) or a slo_*_header one in any case
# -> the config fails to load and names the header, the threshold and the value.
@pytest.mark.parametrize("value", ["fast", "0", "-1", "nan", "inf"])
@pytest.mark.parametrize(
    "name, label",
    [("x-slo-ttft-s", "TTFT"), ("x-slo-tpot-s", "TPOT"), ("X-Llm-D-Request-Timeout-Seconds", "request latency")],
)
def test_api_headers_reject_bad_slo_values(name: str, label: str, value: str) -> None:
    with pytest.raises(ValidationError, match=f"api.headers {name}: invalid {label} SLO value '{value}'"):
        APIConfig(slo_unit="s", slo_request_latency_header="X-LLM-D-Request-Timeout-Seconds", headers={name: value})


# Positive numbers and 'default' load. So does any value under a header that is not read as an SLO:
# x-slo-ttft-s while slo_unit is ms, or a routing header.
def test_api_headers_accept_valid_slo_values() -> None:
    headers = {
        "x-slo-ttft-ms": "0.5",
        "x-slo-tpot-ms": "default",
        "x-slo-request-latency-ms": "1.5e3",
        "x-slo-ttft-s": "0",
        "x-routing-strategy": "fast",
    }
    assert APIConfig(headers=headers).headers == headers
