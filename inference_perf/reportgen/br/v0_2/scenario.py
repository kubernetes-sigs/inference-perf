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
requests. So does ``synthetic`` data when a request carries several inputs (an
embeddings batch, or a rerank query and its documents): the configured
distribution describes one input, not the request.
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
    Distribution,
    DistributionType,
    LoadType,
    ModelServerType,
    RerankConfig,
    SyntheticAgenticConfig,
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

_Length = Union[int, Distribution, str]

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
_IGNORE_EOS_APIS = frozenset(
    {APIType.Completion, APIType.Chat, APIType.Responses, APIType.SGLangGenerate, APIType.VLLMGenerate}
)

_SHAPES = {
    DistributionType.NORMAL: Shape.GAUSSIAN,
    DistributionType.UNIFORM: Shape.UNIFORM,
    DistributionType.FIXED: Shape.FIXED,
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
        output = data.shared_prefix.output_len
        # As in the generator, a legacy output_distribution replaces a plain output_len.
        if isinstance(output, int) and data.shared_prefix.output_distribution is not None:
            output = data.shared_prefix.output_distribution
        return None, output
    if data.type == DataGenType.ConversationReplay and data.conversation_replay is not None:
        return None, data.conversation_replay.output_tokens_per_turn
    if data.type == DataGenType.SyntheticAgentic and data.synthetic_agentic is not None:
        agentic = data.synthetic_agentic
        # input_tokens_per_turn sizes the new user message only: the request also carries the system head, the tool
        # catalog and the transcript. output_tokens_per_turn sizes the answers, and a request that advertises tools
        # turns ignore_eos off, so it is every request's length only without tools and sub-agents.
        plain = _has_tools(agentic) is False and not _may_spawn(agentic)
        return None, agentic.output_tokens_per_turn if plain else None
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
    """conversation_replay, synthetic_agentic, and shared_prefix with multi-turn chat.

    The other data types with sessions (billsum_conversations, session trace replay) report no multi_turn yet;
    docs/br_v0_2.md says so.
    """
    data = config.data
    if data.type == DataGenType.ConversationReplay and data.conversation_replay is not None:
        turns = data.conversation_replay.turns_per_conversation
        return MultiTurn(max_turns=_sequence_length(turns) if turns is not None else None)
    if data.type == DataGenType.SharedPrefix and data.shared_prefix is not None and data.shared_prefix.enable_multi_turn_chat:
        # Every prompt is its own session, so its turns follow the number of requests the stage sends.
        return MultiTurn()
    if data.type == DataGenType.SyntheticAgentic and data.synthetic_agentic is not None:
        requests = _requests_per_session(data.synthetic_agentic)
        # One turn without a tool loop is a session of a single request.
        if requests != SequenceLength(distribution=Shape.FIXED, value=1):
            return MultiTurn(max_turns=requests)
    return None


def _requests_per_session(agentic: SyntheticAgenticConfig) -> Optional[SequenceLength]:
    """The requests of one synthetic_agentic session, which is what the schema counts as turns.

    A user turn is one request per iteration of the tool loop and one for the answer. ``None`` when that is not a
    constant, when sub-agents add requests of their own, and when max_events_per_session could cut a session short.
    """
    has_tools = _has_tools(agentic)
    turns = _sequence_length(agentic.turns_per_session)
    if has_tools is None or turns is None or _may_spawn(agentic):
        return None
    per_turn = 1
    if has_tools:
        # As in the generator, an unset depth is 2.
        depth = _sequence_length(agentic.tool_loop_depth if agentic.tool_loop_depth is not None else 2)
        if depth is None or depth.distribution != Shape.FIXED:
            return None
        per_turn += int(depth.value)
    most = turns.value if turns.distribution == Shape.FIXED else turns.max
    if most is None or most * per_turn > agentic.max_events_per_session:
        return None
    return SequenceLength(
        distribution=turns.distribution,
        value=turns.value * per_turn,
        std_dev=turns.std_dev * per_turn if turns.std_dev is not None else None,
        min=turns.min * per_turn if turns.min is not None else None,
        max=turns.max * per_turn if turns.max is not None else None,
    )


def _has_tools(agentic: SyntheticAgenticConfig) -> Optional[bool]:
    """Whether the agents of a synthetic_agentic run have tools, or ``None`` when some catalogs may be drawn empty."""
    if agentic.tool_catalog_size_per_agent is None:
        return True  # 8 tools in the generator
    size = _sequence_length(agentic.tool_catalog_size_per_agent)
    if size is None:
        return None
    if size.distribution == Shape.FIXED:
        return size.value > 0
    return True if size.min else None


def _may_spawn(agentic: SyntheticAgenticConfig) -> bool:
    return agentic.fanout_probability > 0 and agentic.max_depth > 0


def _sequence_length(length: _Length) -> Optional[SequenceLength]:
    if isinstance(length, int):
        return SequenceLength(distribution=Shape.FIXED, value=length)
    if isinstance(length, str):
        return _expression_length(length)
    shape = _SHAPES.get(length.type, Shape.OTHER)
    if shape == Shape.FIXED:
        # Fixed sampling sends int(mean) and never clips it to [min, max].
        return SequenceLength(distribution=shape, value=int(length.mean))
    return SequenceLength(
        distribution=shape,
        # Uniform sampling draws from [min, max] and ignores mean.
        value=(length.min + length.max) / 2 if shape == Shape.UNIFORM else length.mean,
        std_dev=length.std_dev if shape == Shape.GAUSSIAN else None,
        # The schema needs min >= 0 and max >= 1, which a valid length need not meet (uniform from 0 to 0).
        min=length.min if length.min >= 0 else None,
        max=length.max if length.max >= 1 else None,
    )


def _expression_length(raw: str) -> Optional[SequenceLength]:
    """An expression string: its exact mean, with the bounds that can be proven.

    ``None`` when the mean cannot be derived (``Min``, ``floor``, a product of
    draws) or is infinite, since the schema needs a value.
    """
    expression = Expression(raw, allow_time=False)
    mean = expression.mean()
    if mean is None or not math.isfinite(mean) or mean < 0:
        return None
    if expression.is_constant:
        return SequenceLength(distribution=Shape.FIXED, value=int(mean))
    low, high = expression.bounds or (-math.inf, math.inf)
    return SequenceLength(
        distribution=Shape.OTHER,
        value=mean,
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
