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
"""Conversation replay data generator for agentic workload benchmarking.

Closed-loop continuous replenishment model
------------------------------------------
Each slot (preferred_worker_id) maps to one concurrent conversation. When a
conversation completes all its turns, the slot immediately resets to a fresh
LocalUserSession and starts the next blueprint its worker was handed, from turn
0. This models
steady-state production traffic where a new conversation begins as soon as
the previous one ends.

At steady state, the C active conversations are uniformly distributed across
turn 0..N, so the mean KV-cache context across all active slots matches the
production mean across all active slots.

Usage
-----
Set ``num_conversations >= C`` (the concurrency level). With a larger pool,
slots rotate through their worker's blueprints at conversation boundaries,
prioritizing newly named blueprints over recycled ones. With equality,
each slot replays its own blueprint. For fixed-length conversations, set
``num_requests = C × turns × num_rounds`` for ``num_rounds`` conversations
per slot on average. Allow sufficient requests to warm up the whole pool
before measuring steady-state throughput.

Run each concurrency level as a separate benchmark (fresh state, not stages
of one run) to avoid context accumulating across concurrency levels.
"""

import asyncio
import hashlib
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Generator, List, Optional

import numpy as np
from pydantic import PrivateAttr

from aiohttp import ClientResponse
from inference_perf.apis.base import InferenceAPIData, InferenceInfo, LazyLoadInferenceAPIData
from inference_perf.payloads import RequestMetrics, Text
from inference_perf.apis.completion import CompletionAPIData
from inference_perf.apis.user_session import PROMPT_TOKEN_BUFFER, LocalUserSession, UserSessionCompletionAPIData
from inference_perf.config import (
    APIConfig,
    APIType,
    ConversationReplayConfig,
    DataConfig,
    Distribution,
    DistributionType,
)
from inference_perf.utils.custom_tokenizer import CustomTokenizer
from inference_perf.utils.numeric.distribution import sample_from_distribution

from ..base import DataGenerator, LazyLoadDataMixin

logger = logging.getLogger(__name__)

# Per-turn output length used when output_tokens_per_turn is not configured.
DEFAULT_OUTPUT_TOKENS_PER_TURN = 256


class _ConversationReplayAPIData(UserSessionCompletionAPIData):
    """UserSessionCompletionAPIData with tool call latency simulation.

    After the model generates a response, sleeps for ``tool_call_latency_sec``
    seconds *before* releasing the session lock. This correctly serialises:

        model inference → sleep(tool_call_latency) → next model inference

    while allowing the GPU to serve other concurrent conversations during the
    sleep (the asyncio event loop is not blocked; other slots' requests run).

    If ``tool_call_latency_sec == 0`` the behaviour is identical to the
    parent class.
    """

    tool_call_latency_sec: float = 0.0
    _bound_session: Optional[LocalUserSession] = PrivateAttr(default=None)
    _request_finished_callback: Optional[Callable[[], None]] = PrivateAttr(default=None)

    def bind_request_finished(self, session: LocalUserSession, callback: Callable[[], None]) -> None:
        self._bound_session = session
        self._request_finished_callback = callback

    def on_request_finished(self) -> None:
        callback = self._request_finished_callback
        if callback is None:
            return
        session = self._bound_session
        self._request_finished_callback = None
        self._bound_session = None
        try:
            # Clean up the session this request was created against, not whatever the
            # registry holds for its id now. Never look the id up here: a later stage
            # re-primes the same id with a new object, so an id lookup would find that
            # new session and release the lock a current request holds on it. A session
            # whose stage was torn down needs no cleanup either, and resolving through
            # the user_session property would resurrect the cleared id and make the next
            # stage skip its re-prime.
            if session is not None and session._in_flight is not None and session._in_flight.locked():
                try:
                    session.update_context(getattr(self, "_session_context", session.context))
                finally:
                    if session._in_flight.locked():
                        session._in_flight.release()
        finally:
            callback()

    async def process_response(
        self,
        response: ClientResponse,
        config: APIConfig,
        tokenizer: CustomTokenizer,
        lora_adapter: Optional[str] = None,
    ) -> InferenceInfo:
        # Run the base completion response handler (sets self.model_response,
        # records timing metrics) WITHOUT yet releasing the session lock.
        # We call CompletionAPIData directly to skip UserSessionCompletionAPIData's
        # update_context call so we can inject the sleep in between.
        inference_info = await CompletionAPIData.process_response(self, response, config, tokenizer, lora_adapter)
        self.update_inference_info(inference_info)

        # Simulate tool execution latency while holding the session lock.
        # The next turn of this conversation cannot start until the sleep
        # completes; other conversations' turns run freely during the wait.
        if self.tool_call_latency_sec > 0:
            await asyncio.sleep(self.tool_call_latency_sec)

        # Release the session lock by updating context (allows next turn).
        self.user_session.update_context(self.prompt + self.model_response)
        return inference_info

    async def process_failure(
        self,
        response: Optional[ClientResponse],
        config: APIConfig,
        tokenizer: Optional[CustomTokenizer],
        exception: Exception,
        lora_adapter: Optional[str] = None,
    ) -> Optional[InferenceInfo]:
        # On failure, release the lock without sleeping (no tool was called).
        inference_info = InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=0)))
        self.update_inference_info(inference_info)
        self.user_session.update_context(self._session_context)
        return inference_info


@dataclass
class ConversationBlueprint:
    """Pre-computed plan for a single conversation."""

    conversation_id: int
    num_turns: int
    system_prompt: str
    system_prompt_tokens: int
    dynamic_system_prompt: str = ""
    turn_prompts: List[str] = field(default_factory=list)
    turn_output_lens: List[int] = field(default_factory=list)
    turn_tool_call_latencies: List[float] = field(default_factory=list)


@dataclass
class _ConversationSlotState:
    next_round: int = 0
    busy: bool = False
    blueprint_index: Optional[int] = None
    next_turn: int = 0
    conversation_number: int = 0


class ConversationReplayDataGenerator(DataGenerator, LazyLoadDataMixin):
    """Generates synthetic multi-turn conversations from distribution configs.

    Each conversation has:
    - A two-part system prompt (shared prefix + dynamic per-conversation suffix)
    - N turns with independently sampled input/output token lengths
    - Sequential turn enforcement via LocalUserSession

    Conversations are dispatched round-robin across workers using
    preferred_worker_id for affinity. When all turns of a conversation are
    exhausted, the slot resets its session and takes the next blueprint its own
    worker's token stream named (recycling its own when that pool is active).
    """

    def __init__(
        self,
        api_config: APIConfig,
        config: DataConfig,
        tokenizer: Optional[CustomTokenizer],
    ) -> None:
        super().__init__(api_config, config, tokenizer)

        if self.tokenizer is None:
            raise ValueError("Tokenizer is required for ConversationReplayDataGenerator.")

        cr_config = config.conversation_replay
        if cr_config is None:
            raise ValueError("conversation_replay config is required.")
        self.cr_config: ConversationReplayConfig = cr_config

        # Tokenizer vocab size for random token generation
        hf_tokenizer = self.tokenizer.get_tokenizer()
        if hasattr(hf_tokenizer, "vocab_size") and hf_tokenizer.vocab_size is not None:
            self.vocab_size: int = hf_tokenizer.vocab_size
        elif hasattr(hf_tokenizer, "get_vocab") and callable(hf_tokenizer.get_vocab):
            self.vocab_size = len(hf_tokenizer.get_vocab())
        else:
            try:
                self.vocab_size = len(hf_tokenizer)
            except TypeError as e:
                raise ValueError("Cannot determine tokenizer vocabulary size.") from e
        if self.vocab_size <= 0:
            raise ValueError(f"Tokenizer vocabulary size must be positive, got {self.vocab_size}.")

        # Seeded RNG for deterministic generation
        self.rng = np.random.default_rng(self.cr_config.seed)
        self.max_model_len = self.cr_config.max_model_len or 225000

        # Fail here rather than mid-run: truncation can only clamp, so an output ceiling that
        # consumes the whole context would silently send empty prompts for the entire benchmark.
        out_dist = self.cr_config.output_tokens_per_turn
        if out_dist is None:
            output_ceiling, ceiling_desc = DEFAULT_OUTPUT_TOKENS_PER_TURN, "the default output length"
        elif out_dist.type == DistributionType.FIXED:
            # Fixed sampling returns int(mean) directly and is never clipped to max.
            output_ceiling, ceiling_desc = int(out_dist.mean), "output_tokens_per_turn.mean"
        else:
            output_ceiling, ceiling_desc = out_dist.max, "output_tokens_per_turn.max"

        if output_ceiling + PROMPT_TOKEN_BUFFER >= self.max_model_len:
            raise ValueError(
                f"{ceiling_desc} ({output_ceiling}) leaves no room for a prompt within "
                f"max_model_len ({self.max_model_len}) after reserving the "
                f"{PROMPT_TOKEN_BUFFER} token safety buffer. Lower it below "
                f"{self.max_model_len - PROMPT_TOKEN_BUFFER} or raise max_model_len."
            )

        # Cache for the currently active stage's shared system prompt
        self._current_stage_id: Optional[int] = None
        self._current_shared_prompt: Optional[str] = None

        # Build conversation blueprints
        self.blueprints: List[ConversationBlueprint] = []
        self.user_sessions: List[LocalUserSession] = []
        self._build_conversations()
        self._slot_states = [_ConversationSlotState() for _ in self.blueprints]
        self._ready_slots: deque[int] = deque()
        # The blueprints this worker's own token stream has named: the ones no
        # slot is running (new arrivals first, recycled ones FIFO), and the full
        # set already named.
        self._available_blueprints: deque[int] = deque()
        self._pooled_blueprints: set[int] = set()
        self._scheduler_stage_id: Optional[int] = None

        logger.info(
            "ConversationReplayDataGenerator: %d conversations, %d total turns",
            len(self.blueprints),
            sum(bp.num_turns for bp in self.blueprints),
        )

    # -- BaseGenerator interface ------------------------------------------

    def get_supported_apis(self) -> List[APIType]:
        return [APIType.Completion]

    def is_io_distribution_supported(self) -> bool:
        return True

    def is_shared_prefix_supported(self) -> bool:
        return False

    def is_preferred_worker_requested(self) -> bool:
        return True

    def preferred_worker_count(self) -> Optional[int]:
        # get_data pins request i to worker i % len(blueprints).
        return len(self.blueprints)

    # -- LazyLoadDataMixin interface --------------------------------------

    def load_lazy_data(self, data: LazyLoadInferenceAPIData) -> InferenceAPIData:
        if self._scheduler_stage_id != data.stage_id:
            self._slot_states = [_ConversationSlotState() for _ in self.blueprints]
            self._ready_slots.clear()
            self._available_blueprints.clear()
            self._pooled_blueprints.clear()
            self._scheduler_stage_id = data.stage_id

        # Every token names one blueprint, and loadgen routes a token by its
        # preferred_worker_id, so the blueprints one worker can reach are exactly
        # the ones its own tokens name. Collecting them on sight therefore keeps
        # each worker inside its share without knowing the worker count, which no
        # request carries: a worker only ever pools a blueprint it was handed.
        candidate_idx = data.data_index % len(self.blueprints)
        if candidate_idx not in self._pooled_blueprints:
            self._pooled_blueprints.add(candidate_idx)
            # A first pass should open the pool rather than replay returned
            # blueprints while newly discovered ones wait behind them.
            self._available_blueprints.appendleft(candidate_idx)

        if self._ready_slots:
            conv_idx = self._ready_slots.popleft()
        elif not self._slot_states[candidate_idx].busy:
            conv_idx = candidate_idx
        else:
            raise RuntimeError(
                "Conversation replay has no ready conversation for an available request slot. "
                "Ensure concurrency_level does not exceed num_conversations."
            )

        slot = self._slot_states[conv_idx]
        slot.busy = True
        previous_blueprint = slot.blueprint_index
        rollover = previous_blueprint is not None and slot.next_turn == self.blueprints[previous_blueprint].num_turns
        if previous_blueprint is None:
            # Keep the slot's own blueprint only if rotation has not already
            # handed it to another slot. Otherwise take a genuinely free one.
            blueprint_index = conv_idx if conv_idx in self._available_blueprints else self._available_blueprints[0]
            turn_idx = 0
        elif rollover:
            # A finished conversation hands its slot to the next blueprint its
            # worker's token stream named; with the whole pool active there is
            # none left, so the slot keeps its own and replays it as before.
            blueprint_index = self._available_blueprints[0] if self._available_blueprints else previous_blueprint
            turn_idx = 0
        else:
            blueprint_index = previous_blueprint
            turn_idx = slot.next_turn
        bp = self.blueprints[blueprint_index]
        round_num = slot.next_round
        convo_num = slot.conversation_number + int(rollover)
        try:
            # Re-prime if the session was cleared (e.g. LoadGenerator calls
            # LocalUserSession.clear_instances() between load stages). Without this,
            # subsequent stages would dispatch with empty session_context, losing the
            # system_prompt the conversation was built around.
            expected_session_id = self.user_sessions[conv_idx].user_session_id
            if expected_session_id not in LocalUserSession._instances:
                # Get or generate the shared system prompt for this stage.
                shared_prompt = self._get_or_generate_shared_prompt(data.stage_id)
                bp.system_prompt = self._build_system_prompt(shared_prompt, bp.dynamic_system_prompt)

                self.user_sessions[conv_idx] = self._new_session(
                    user_session_id=expected_session_id,
                    context=bp.system_prompt,
                    system_prompt=bp.system_prompt,
                )
                logger.debug("Slot %d: refreshed system prompt and re-primed session %s", conv_idx, expected_session_id)

            # Rollover happens only after the slot's preceding request has
            # completed and returned it to the ready pool. The id carries the stage
            # because get_data() restarts data_index at 0 every stage while the slot
            # keeps its previous id: without it, a stage-1 slot re-primed as
            # slot_0_convo_1 would roll over onto slot_0_convo_1 again instead of
            # starting a new conversation.
            if rollover or (previous_blueprint is None and blueprint_index != conv_idx):
                # Rollover and a fresh slot assigned another blueprint both need
                # that blueprint's context with the current stage's shared prefix.
                shared_prompt = self._get_or_generate_shared_prompt(data.stage_id)
                bp.system_prompt = self._build_system_prompt(shared_prompt, bp.dynamic_system_prompt)
                self.user_sessions[conv_idx] = self._new_session(
                    user_session_id=f"stage_{data.stage_id}_slot_{conv_idx}_convo_{convo_num}",
                    context=bp.system_prompt,
                    system_prompt=bp.system_prompt,
                )
                logger.debug("Slot %d starting conversation %d", conv_idx, convo_num)

            latency = bp.turn_tool_call_latencies[turn_idx] if bp.turn_tool_call_latencies else 0.0
            session = self.user_sessions[conv_idx]
            request = _ConversationReplayAPIData(
                prompt=bp.turn_prompts[turn_idx],
                max_tokens=bp.turn_output_lens[turn_idx],
                user_session_id=session.user_session_id,
                target_round=round_num,
                tool_call_latency_sec=latency,
            )
            request.bind_request_finished(session, lambda: self._release_slot(conv_idx, data.stage_id))
            # Hand the slot over only once the request exists: a failed
            # materialization must not consume a blueprint or skip a turn.
            if blueprint_index in self._available_blueprints:
                self._available_blueprints.remove(blueprint_index)
            if previous_blueprint is not None and previous_blueprint != blueprint_index:
                self._available_blueprints.append(previous_blueprint)
            slot.blueprint_index = blueprint_index
            slot.next_turn = turn_idx + 1
            slot.conversation_number = convo_num
            slot.next_round += 1
            return request
        except Exception:
            self._release_slot(conv_idx, data.stage_id)
            raise

    # -- DataGenerator interface ------------------------------------------

    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        if not self.blueprints:
            return

        i = 0
        while True:
            conv_idx = i % len(self.blueprints)
            yield LazyLoadInferenceAPIData(
                data_index=i,
                preferred_worker_id=conv_idx,
            )
            i += 1

    # -- Internal ---------------------------------------------------------

    def _new_session(self, user_session_id: str, context: str, system_prompt: str = "") -> LocalUserSession:
        # A session id must map to exactly one object. Requests resolve their
        # session by id late (UserSessionCompletionAPIData.user_session), so
        # replacing the object for a live id would leave an in-flight request
        # reading context from the old one and writing its response to the new
        # one: turns parked in get_context() are never woken (the stage then hangs
        # forever), and a straggler's response lands in the wrong conversation's
        # history. Reuse only a session this generator owns: the registry is
        # process-global, so another generator's entry under the same id carries
        # that generator's system prompt, history and limits.
        existing = LocalUserSession._instances.get(user_session_id)
        if existing is not None and any(existing is owned for owned in self.user_sessions):
            return existing
        session = LocalUserSession(
            user_session_id=user_session_id,
            context=context,
            system_prompt=system_prompt,
            tokenizer=self.tokenizer,
            max_model_len=self.max_model_len,
        )
        LocalUserSession._instances[user_session_id] = session
        return session

    def _release_slot(self, conv_idx: int, stage_id: int) -> None:
        if stage_id != self._scheduler_stage_id:
            return
        slot = self._slot_states[conv_idx]
        if not slot.busy:
            return
        slot.busy = False
        self._ready_slots.append(conv_idx)

    def _get_or_generate_shared_prompt(self, stage_id: int) -> str:
        """Get or generate the shared system prompt prefix for a specific stage using a derived stable seed."""
        if self._current_shared_prompt is None or self._current_stage_id != stage_id:
            if stage_id == 0:
                # BACKWARDS COMPATIBILITY: Stage 0 must use the shared global self.rng
                # to maintain the exact sequence of calls at startup, ensuring existing
                # benchmark seeds generate identical conversation blueprints.
                self._current_shared_prompt = self._generate_random_token_text(self.cr_config.shared_system_prompt_len)
            else:
                # Later stages derive their seed stably from the base seed and stage ID.
                # This happens dynamically at runtime (post-setup) and uses local isolated RNGs.
                seed_str = f"{self.cr_config.seed}_stage_{stage_id}"
                hash_digest = hashlib.sha256(seed_str.encode("utf-8")).digest()
                derived_seed = int.from_bytes(hash_digest[:4], byteorder="little")
                local_rng = np.random.default_rng(derived_seed)

                self._current_shared_prompt = self._generate_random_token_text(
                    self.cr_config.shared_system_prompt_len, rng=local_rng
                )
            self._current_stage_id = stage_id
        return self._current_shared_prompt

    def _build_system_prompt(self, shared_prompt: str, dynamic_prompt: str) -> str:
        """Combine shared prompt prefix and dynamic prompt suffix with a space."""
        return f"{shared_prompt} {dynamic_prompt}" if dynamic_prompt else shared_prompt

    def _sample_distribution(self, dist: Distribution, count: int) -> List[int]:
        """Sample ``count`` values from a Distribution."""
        arr = sample_from_distribution(dist, count, rng=self.rng)
        return [int(v) for v in arr]

    def _generate_random_token_text(self, num_tokens: int, rng: Optional[np.random.Generator] = None) -> str:
        """Generate random text that is approximately ``num_tokens`` long."""
        if num_tokens <= 0:
            return ""
        assert self.tokenizer is not None
        hf_tokenizer = self.tokenizer.get_tokenizer()
        use_rng = rng if rng is not None else self.rng
        token_ids = use_rng.integers(0, self.vocab_size, size=num_tokens).tolist()
        return str(hf_tokenizer.decode(token_ids, skip_special_tokens=True))

    def _build_conversations(self) -> None:
        """Pre-generate all conversation blueprints deterministically."""
        cfg = self.cr_config
        n = cfg.num_conversations

        # Sample per-conversation parameters
        if cfg.turns_per_conversation is not None:
            turn_counts = self._sample_distribution(cfg.turns_per_conversation, n)
        else:
            turn_counts = [10] * n  # default fallback

        if cfg.dynamic_system_prompt_len is not None:
            dynamic_lens = self._sample_distribution(cfg.dynamic_system_prompt_len, n)
        else:
            dynamic_lens = [0] * n

        # Generate shared system prompt once (for stage 0)
        shared_prompt_text = self._get_or_generate_shared_prompt(0)

        total_turns = sum(turn_counts)
        logger.info(
            "Building %d conversations (%d total turns, shared prompt %d tokens)",
            n,
            total_turns,
            cfg.shared_system_prompt_len,
        )

        # Sample all turn-level parameters at once for efficiency
        if cfg.input_tokens_per_turn is not None:
            all_input_lens = self._sample_distribution(cfg.input_tokens_per_turn, total_turns)
        else:
            all_input_lens = [512] * total_turns

        if cfg.output_tokens_per_turn is not None:
            all_output_lens = self._sample_distribution(cfg.output_tokens_per_turn, total_turns)
        else:
            all_output_lens = [DEFAULT_OUTPUT_TOKENS_PER_TURN] * total_turns

        if cfg.tool_call_latency_sec is not None:
            # Sample latencies as floats (seconds); re-use the same distribution
            # machinery but convert from the integer output to float seconds.
            all_tool_latencies: List[float] = [
                float(v) for v in self._sample_distribution(cfg.tool_call_latency_sec, total_turns)
            ]
        else:
            all_tool_latencies = []

        # Build each conversation
        turn_offset = 0
        for conv_id in range(n):
            num_turns = turn_counts[conv_id]

            # Two-part system prompt: shared prefix + dynamic suffix
            dynamic_text = self._generate_random_token_text(dynamic_lens[conv_id])
            system_prompt = self._build_system_prompt(shared_prompt_text, dynamic_text)

            # Generate turn prompts via batch decode
            turn_input_lens = all_input_lens[turn_offset : turn_offset + num_turns]
            turn_output_lens_list = all_output_lens[turn_offset : turn_offset + num_turns]
            turn_tool_latencies = all_tool_latencies[turn_offset : turn_offset + num_turns] if all_tool_latencies else []
            turn_offset += num_turns

            # Batch generate token IDs then decode
            turn_prompts: List[str] = []
            for tlen in turn_input_lens:
                turn_prompts.append(self._generate_random_token_text(tlen))

            bp = ConversationBlueprint(
                conversation_id=conv_id,
                num_turns=num_turns,
                system_prompt=system_prompt,
                system_prompt_tokens=cfg.shared_system_prompt_len + dynamic_lens[conv_id],
                dynamic_system_prompt=dynamic_text,
                turn_prompts=turn_prompts,
                turn_output_lens=turn_output_lens_list,
                turn_tool_call_latencies=turn_tool_latencies,
            )
            self.blueprints.append(bp)

            # Create a LocalUserSession with the system prompt as initial context
            self.user_sessions.append(
                self._new_session(
                    user_session_id=f"conv_{conv_id}",
                    context=system_prompt,
                    system_prompt=system_prompt,
                )
            )
