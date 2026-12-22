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
"""Describe the load a stage sent as the ``scenario.load`` block of a BR0.2 report.

The block comes from the run's config and the stage's runtime info, with one
exception: the schema requires an input length, so a data type without an input
distribution in its config, or with one written as an expression whose mean
cannot be derived, reports the mean input length of the stage's successful
requests.
``scenario.stack`` is never inference-perf's to write.
"""

from __future__ import annotations

import math
from importlib.metadata import PackageNotFoundError, version
from typing import Optional, Tuple, Union

from inference_perf.client.server_metrics.base import StageRuntimeInfo
from inference_perf.config import (
    APIType,
    Config,
    DataGenType,
    LoadType,
    ModelServerType,
    RerankConfig,
    TraceFormat,
)
from inference_perf.config.redaction import redact
from inference_perf.utils.numeric.expression import Expression

from .schema import Distribution as Shape
from .schema import (
    Load,
    LoadMetadata,
    LoadNative,
    LoadPrefix,
    LoadSource,
    LoadStandardized,
    MultiTurn,
    Results,
    SequenceLength,
    WorkloadGenerator,
)

_Length = Union[int, str]

# RANDOM: token ids drawn from the tokenizer vocabulary. SAMPLED: text from a dataset, a trace or a corpus.
_SOURCES = {
    DataGenType.Random: LoadSource.RANDOM,
    DataGenType.SharedPrefix: LoadSource.RANDOM,
    DataGenType.ConversationReplay: LoadSource.RANDOM,
    DataGenType.ShareGPT: LoadSource.SAMPLED,
    DataGenType.Synthetic: LoadSource.SAMPLED,
    DataGenType.CNNDailyMail: LoadSource.SAMPLED,
    DataGenType.InfinityInstruct: LoadSource.SAMPLED,
    DataGenType.BillsumConversations: LoadSource.SAMPLED,
    DataGenType.OTelTraceReplay: LoadSource.SAMPLED,
    DataGenType.WekaTraceReplay: LoadSource.SAMPLED,
    DataGenType.TraceLabTraceReplay: LoadSource.SAMPLED,
    DataGenType.VisionArena: LoadSource.SAMPLED,
    DataGenType.SyntheticAgentic: LoadSource.SAMPLED,
}

# The API types whose requests carry ignore_eos (at the top level or in sampling_params). The others generate no
# tokens or have no such option, so a configured output length is a cap there, not the length generated.
_IGNORE_EOS_APIS = frozenset({APIType.Completion, APIType.Chat, APIType.Responses, APIType.SGLangGenerate})

_SHAPES = {
    "Normal": Shape.GAUSSIAN,
    "Uniform": Shape.UNIFORM,
}


def build_load(config: Config, stage_info: StageRuntimeInfo, results: Results) -> Optional[Load]:
    """Build ``scenario.load`` for one stage.

    ``results`` is the stage's own results block, read only for the input
    length when the config has no input distribution. ``None`` when no input
    length is known, since the schema cannot describe a load without one.
    """
    configured_input, configured_output = _configured_lengths(config)
    input_seq_len = _sequence_length(configured_input) if configured_input is not None else None
    if input_seq_len is None:
        input_seq_len = _sent_input_length(results)
    if input_seq_len is None:
        return None
    output_seq_len = None
    # The schema records an output length only where it is enforced.
    if configured_output is not None and _output_enforced(config):
        output_seq_len = _sequence_length(configured_output)
    rate_qps = None
    # The schema needs a positive rate. A stage at rate 0, or a rate expression whose mean over an early-stopped stage
    # is 0, sent no paced load to describe.
    if config.load.type in (LoadType.CONSTANT, LoadType.POISSON) and stage_info.rate > 0:
        rate_qps = stage_info.rate
    return Load(
        metadata=LoadMetadata(),
        standardized=LoadStandardized(
            tool=WorkloadGenerator.INFERENCE_PERF,
            tool_version=_tool_version(),
            source=_source(config),
            stage=stage_info.stage_id,
            input_seq_len=input_seq_len,
            output_seq_len=output_seq_len,
            prefix=_prefix(config),
            multi_turn=_multi_turn(config),
            rate_qps=rate_qps,
            concurrency=stage_info.concurrency_level if config.load.type == LoadType.CONCURRENT else None,
        ),
        native=LoadNative(config=redact(config.model_dump(mode="json", by_alias=True, exclude_none=True), Config)),
    )


def _source(config: Config) -> LoadSource:
    data = config.data
    # A Mooncake trace replays as random data, but MooncakeTraceDataGenerator builds its prompts from corpus text.
    if data.type == DataGenType.Random and data.trace is not None and data.trace.format == TraceFormat.MOONCAKE:
        return LoadSource.SAMPLED
    return _SOURCES.get(data.type, LoadSource.UNKNOWN)


def _output_enforced(config: Config) -> bool:
    """Whether each request generates its configured output length in full.

    ``server.ignore_eos`` must be on, the API type must send it, and the server must honor it: Ollama has no such
    option on any route.
    """
    server = config.server
    return (
        server is not None
        and server.ignore_eos
        and server.type != ModelServerType.OLLAMA
        and config.api.type in _IGNORE_EOS_APIS
    )


def _inputs_per_request(config: Config) -> int:
    """How many inputs one request carries: an embeddings batch, a rerank query and its documents, or a
    generative scoring query and its items."""
    api = config.api
    if api.type == APIType.Embeddings:
        return api.embeddings.batch_size if api.embeddings else 1
    if api.type == APIType.Rerank:
        return (api.rerank or RerankConfig()).document_count + 1
    if api.type == APIType.VLLMGenerativeScoring:
        # As in the synthetic generator, which draws item_count + 1 lengths per request.
        return (api.vllm_generative_scoring.item_count if api.vllm_generative_scoring else 1) + 1
    return 1


def _configured_lengths(config: Config) -> Tuple[Optional[_Length], Optional[_Length]]:
    """The input and output lengths the data config sets, for the data types that read them."""
    data = config.data
    if data.type == DataGenType.Synthetic and _inputs_per_request(config) > 1:
        # The generator draws one length per input, so a request's input is a sum of draws: the sent mean describes it.
        return None, data.output_distribution
    if data.type == DataGenType.Synthetic or (data.type == DataGenType.Random and data.trace is None):
        return data.input_distribution, data.output_distribution
    if data.type == DataGenType.SharedPrefix and data.shared_prefix is not None:
        return None, data.shared_prefix.output_len
    if data.type == DataGenType.ConversationReplay and data.conversation_replay is not None:
        return None, data.conversation_replay.output_tokens_per_turn
    return None, None


def _prefix(config: Config) -> Optional[LoadPrefix]:
    shared = config.data.shared_prefix
    if config.data.type != DataGenType.SharedPrefix or shared is None:
        return None
    prefix_len = _sequence_length(shared.system_prompt_len)
    if prefix_len is None:
        # The schema cannot describe a prefix without its length.
        return None
    return LoadPrefix(
        prefix_len=prefix_len,
        num_groups=shared.num_groups,
        num_users_per_group=shared.num_prompts_per_group,
        num_prefixes=1,
    )


def _multi_turn(config: Config) -> Optional[MultiTurn]:
    """conversation_replay, and shared_prefix with multi-turn chat.

    The other data types with sessions (synthetic_agentic, billsum_conversations, session trace replay) report no
    multi_turn yet; docs/br_v0_2.md says so.
    """
    data = config.data
    if data.type == DataGenType.ConversationReplay and data.conversation_replay is not None:
        turns = data.conversation_replay.turns_per_conversation
        return MultiTurn(max_turns=_sequence_length(turns) if turns is not None else None)
    if data.type == DataGenType.SharedPrefix and data.shared_prefix is not None and data.shared_prefix.enable_multi_turn_chat:
        # Every prompt is its own session, so its turns follow the number of requests the stage sends.
        return MultiTurn()
    return None


def _sequence_length(length: _Length) -> Optional[SequenceLength]:
    if isinstance(length, int):
        return SequenceLength(distribution=Shape.FIXED, value=length)
    return _expression_length(length)


def _expression_length(raw: str) -> Optional[SequenceLength]:
    """An expression string: its distribution shape, mean, and proven bounds.

    ``None`` when the expression cannot be summarized (composite expressions
    under rounding/clamping, products of draws, ``Piecewise``, or an infinite
    or negative mean), since the schema needs a non-negative finite value.
    """
    summary = Expression(raw, allow_time=False).describe()
    if summary is None or summary.mean < 0:
        return None
    if summary.is_constant:
        return SequenceLength(distribution=Shape.FIXED, value=int(summary.mean))
    low, high = summary.bounds or (-math.inf, math.inf)
    shape = _SHAPES.get(summary.name, Shape.OTHER) if summary.name is not None else Shape.OTHER
    return SequenceLength(
        distribution=shape,
        value=summary.mean,
        std_dev=summary.std_dev if shape == Shape.GAUSSIAN else None,
        min=math.floor(low) if math.isfinite(low) and low >= 0 else None,
        max=math.ceil(high) if math.isfinite(high) and high >= 1 else None,
    )


def _sent_input_length(results: Results) -> Optional[SequenceLength]:
    performance = results.request_performance
    aggregate = performance.aggregate if performance is not None else None
    requests = aggregate.requests if aggregate is not None else None
    sent = requests.input_length if requests is not None else None
    if sent is None:
        return None
    return SequenceLength(distribution=Shape.OTHER, value=sent.mean)


def _tool_version() -> str:
    try:
        return version("inference-perf")
    except PackageNotFoundError:
        return "unknown"
