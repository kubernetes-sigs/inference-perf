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
import logging
import asyncio
from typing import List, Optional, Sequence
from pydantic import ConfigDict, Field, PrivateAttr

from aiohttp import ClientResponse
from inference_perf.apis import ChatMessage, CompletionAPIData, InferenceInfo, ResponsesAPIData, VLLMGenerateAPIData
from inference_perf.apis.response_errors import InvalidResponseError
from inference_perf.apis.responses import usage_count
from inference_perf.payloads import RequestBody, RequestMetrics, Text
from inference_perf.utils.custom_tokenizer import CustomTokenizer
from inference_perf.config import APIConfig

logger = logging.getLogger(__name__)

# Reserved on top of max_tokens when truncating, to absorb client/server tokenization differences.
PROMPT_TOKEN_BUFFER = 200


class LocalUserSession:
    user_session_id: str
    context: str
    system_prompt: str
    max_model_len: Optional[int]
    history: list[str]

    _instances: dict[str, "LocalUserSession"] = {}

    def __init__(
        self,
        user_session_id: str,
        context: str = "",
        system_prompt: str = "",
        tokenizer: Optional[CustomTokenizer] = None,
        max_model_len: Optional[int] = None,
        accumulate_history: Optional[bool] = None,
        preserve_initial_prompt_boundary: bool = False,
    ):
        self.user_session_id = user_session_id
        self.context = context if context else ""
        self.system_prompt = system_prompt
        # Whether update_context accumulates response history, fixed at construction.
        # system_prompt cannot remain the control flag because request-time truncation
        # may empty its text and otherwise switch behavior for subsequent turns.
        # Keep the legacy non-empty-system-prompt behavior for existing callers, while
        # allowing intentionally empty-prefix sessions to opt into history accumulation.
        self._accumulates_history: bool = bool(system_prompt) if accumulate_history is None else accumulate_history
        # Shared-prefix generation decodes prefix + question jointly. In that
        # workload the question stores the exact decoded remainder, so adding a
        # separator would change the generated prompt. Other session workloads
        # provide independently decoded pieces and retain the legacy separator.
        self._preserves_initial_prompt_boundary = preserve_initial_prompt_boundary
        self.tokenizer = tokenizer
        self.max_model_len = max_model_len
        self.history = []
        self._current_round = 0
        self._in_flight: Optional[asyncio.Lock] = None
        # Truncation warnings fire once per session; a per-request log would flood a full run.
        self._warned_empty_budget: bool = False
        self._warned_system_prompt_dropped: bool = False

    @classmethod
    def get_instance(cls, user_session_id: str) -> "LocalUserSession":
        if user_session_id not in cls._instances:
            cls._instances[user_session_id] = LocalUserSession(user_session_id)
        return cls._instances[user_session_id]

    @classmethod
    def clear_instances(cls) -> None:
        cls._instances.clear()

    def _derives_context_from_history(self) -> bool:
        # Such a session rebuilds its context from its history each time a response is
        # stored. Any other session's context is the last response, verbatim.
        return bool(self._accumulates_history and self.tokenizer and self.max_model_len)

    def _ensure_initialized(self) -> None:
        if self._in_flight is None:
            self._in_flight = asyncio.Lock()

    async def get_context(self, round: int) -> str:
        """Wait for the session's turn, take it, and return the conversation so far."""
        self._ensure_initialized()
        assert self._in_flight is not None
        # The lock is the queue: asyncio.Lock hands the turn over in arrival order, skips
        # a waiter that was cancelled, and passes the turn on when a waiter is cancelled
        # after it was woken.
        await self._in_flight.acquire()
        self._current_round += 1
        return self.context

    def update_context(self, response: str) -> None:
        """End the turn with ``response`` as the conversation so far."""
        # The turn is given back even if storing the response raises, so one bad
        # response does not leave the session's later turns waiting forever.
        try:
            self._store_response(response)
        finally:
            self.release_turn()

    def _store_response(self, response: str) -> None:
        # The tokenizer and max_model_len checks repeat what the method already
        # established; they are here to narrow the Optional types for the body.
        if self._derives_context_from_history() and self.tokenizer and self.max_model_len:
            if self._preserves_initial_prompt_boundary:
                prefix = self.system_prompt + "".join(self.history)
                turn_content = response[len(prefix) :]
            else:
                # The request joined the system prompt, the history and this turn's prompt with
                # single spaces. Drop only the space before this turn; stripping more would cut a
                # leading space of the prompt or a trailing newline the server generated.
                prefix = " ".join(part for part in (self.system_prompt, " ".join(self.history)) if part)
                turn_content = response[len(prefix) :]
                if prefix and turn_content.startswith(" "):
                    turn_content = turn_content[1:]
            if turn_content:
                self.history.append(turn_content)

            history_str = "".join(self.history) if self._preserves_initial_prompt_boundary else " ".join(self.history)
            system_tokens = self.tokenizer.count_tokens(self.system_prompt)
            history_tokens = self.tokenizer.count_tokens(history_str)

            if system_tokens + history_tokens > self.max_model_len:
                while self.history:
                    history_str = "".join(self.history) if self._preserves_initial_prompt_boundary else " ".join(self.history)
                    history_tokens = self.tokenizer.count_tokens(history_str)
                    if system_tokens + history_tokens <= self.max_model_len:
                        break
                    self.history.pop(0)

            if self._preserves_initial_prompt_boundary:
                self.context = self.system_prompt + "".join(self.history)
            else:
                self.context = (
                    self.system_prompt + " " + " ".join(self.history)
                    if self.history and self.system_prompt
                    else " ".join(self.history)
                    if self.history
                    else self.system_prompt
                )
        else:
            self.context = response

    def abandon_turn(self, context: str) -> None:
        """End a turn that got no response, leaving the conversation as it was.

        ``context`` is the context the turn was given. A session that accumulates history
        derives its context from that history, which the turn did not add to, so there is
        nothing to restore; replaying ``context`` through update_context would append its
        tail to the history as if it were a new turn.
        """
        if not self._derives_context_from_history():
            self.context = context
        self.release_turn()

    def release_turn(self) -> None:
        """Give the turn back, which hands it to the next waiting turn."""
        self._ensure_initialized()
        assert self._in_flight is not None
        # Release defensively: release() on a lock that is not held raises
        # RuntimeError("Lock is not acquired."). Skip if already released.
        if self._in_flight.locked():
            self._in_flight.release()


class UserSessionCompletionAPIData(CompletionAPIData):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    user_session_id: str = Field(exclude=True)
    target_round: int
    # The session whose turn this request holds, from to_request_body until the turn ends.
    # The object, not the id: a later stage re-primes the same id with a new session, and
    # the turn must be given back to the session it was taken from.
    _held_session: Optional[LocalUserSession] = PrivateAttr(default=None)

    @property
    def user_session(self) -> LocalUserSession:
        return LocalUserSession.get_instance(self.user_session_id)

    def _end_turn(self, response: Optional[str] = None) -> None:
        """Give the session's turn back.

        ``response`` is the conversation so far, ending with the model's response. None
        means the turn got no response and leaves the conversation as it was.

        Does nothing unless this request holds the turn, so a request ends its turn once
        however many of process_response, process_failure, on_completion and
        on_request_finished run for it.
        """
        session = self._held_session
        if session is None:
            return
        self._held_session = None
        if response is None:
            session.abandon_turn(self._session_context)
        else:
            session.update_context(response)

    def on_request_finished(self) -> None:
        # The worker calls this once when the request's task ends, whatever the client
        # did. A request still holding its turn here was cancelled in flight or was
        # never completed or failed by its client: give the turn back with the
        # conversation unchanged, so the session's next turn is not left waiting.
        self._end_turn()

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        # The completion limit this request will carry. Read, not assigned: the base class owns
        # resolving the sentinel, and truncation only needs the value it will resolve to.
        effective_max_tokens = self.max_tokens if self.max_tokens != 0 else max_tokens

        session = self.user_session
        self._session_context = await session.get_context(self.target_round)
        self._held_session = session

        if session.tokenizer and session.max_model_len:
            # Reserve the limit this request will send, not the client-wide default.
            # Clamped rather than raised on: this runs outside the client's failure handling, so an
            # exception would abort the stage. Conversation replay rejects an unusable output
            # ceiling when its datagen is built, so the warnings below are a backstop for other
            # session sources and for values that check cannot anticipate; they keep a squeezed
            # budget visible instead of silently gutting the prompt.
            target_len = max(0, session.max_model_len - effective_max_tokens - PROMPT_TOKEN_BUFFER)
            if target_len == 0 and not session._warned_empty_budget:
                session._warned_empty_budget = True
                logger.warning(
                    "Session %s: max_tokens=%d leaves no prompt budget within max_model_len=%d "
                    "(%d token buffer); prompts are being sent empty. Lower max_tokens or raise "
                    "max_model_len.",
                    self.user_session_id,
                    effective_max_tokens,
                    session.max_model_len,
                    PROMPT_TOKEN_BUFFER,
                )
            hf_tokenizer = session.tokenizer.get_tokenizer()

            system_prompt = session.system_prompt
            history = list(session.history)
            current_prompt = self.prompt

            def get_text(sys: str, hist: list[str], curr: str) -> str:
                if not session._preserves_initial_prompt_boundary:
                    parts = []
                    if sys:
                        parts.append(sys)
                    if hist:
                        parts.append(" ".join(hist))
                    if curr:
                        parts.append(curr)
                    return " ".join(parts)

                # Shared-prefix questions are decoded from prefix + question
                # token IDs. Keep that exact first boundary in history so every
                # later request starts with the prior prompt and response.
                history_text = "".join(hist)
                result = sys + history_text
                if curr:
                    if not history_text:
                        return result + curr
                    if result and not result[-1].isspace() and not curr[0].isspace():
                        result += " "
                    result += curr
                return result

            combined_text = get_text(system_prompt, history, current_prompt)
            token_ids = hf_tokenizer.encode(combined_text)

            if len(token_ids) > target_len:
                # Truncation logic: remove messages from history (oldest) until the combined text fits within the target length
                # This ensures we send the most recent messages to the model while also keeping the system prompt and shared
                # system prompt + history context as long as possible.
                while history and len(token_ids) > target_len:
                    history.pop(0)
                    combined_text = get_text(system_prompt, history, current_prompt)
                    token_ids = hf_tokenizer.encode(combined_text)

                # If history is empty and it still exceeds target_len, truncate system/current prompt
                if len(token_ids) > target_len:
                    system_ids = hf_tokenizer.encode(system_prompt)
                    current_ids = hf_tokenizer.encode(current_prompt)

                    available_for_system = target_len - len(current_ids)

                    if available_for_system > 0:
                        system_ids = system_ids[:available_for_system]
                        decoded_sys = hf_tokenizer.decode(system_ids, skip_special_tokens=True)
                        system_prompt = decoded_sys if isinstance(decoded_sys, str) else " ".join(decoded_sys)
                    else:
                        # Zero budget is already reported above, so only warn here when the budget
                        # is positive but still cannot fit both the input and the system prompt.
                        if target_len > 0 and not session._warned_system_prompt_dropped:
                            session._warned_system_prompt_dropped = True
                            logger.warning(
                                "Session %s: the prompt budget of %d tokens (max_model_len=%d, "
                                "max_tokens=%d) cannot fit both this turn's input and the system "
                                "prompt, so the system prompt is being dropped and the input may "
                                "be truncated. Reported results will not reflect the configured "
                                "prompt shape.",
                                self.user_session_id,
                                target_len,
                                session.max_model_len,
                                effective_max_tokens,
                            )
                        system_prompt = ""
                        current_ids = current_ids[:target_len]
                        decoded_curr = hf_tokenizer.decode(current_ids, skip_special_tokens=True)
                        current_prompt = decoded_curr if isinstance(decoded_curr, str) else " ".join(decoded_curr)

                    combined_text = get_text(system_prompt, [], current_prompt)

                    if system_prompt != session.system_prompt:
                        session.system_prompt = system_prompt

            # update_context bounds accumulated history against the absolute model context.
            # This request applies the smaller request-specific prompt budget because max_tokens
            # can vary between turns and is not known when the preceding response is stored.
            # TODO: the truncated system prompt and history are written back here, so one tight
            # request permanently discards context that might fit in a later request.
            session.history = history
            session.context = (
                system_prompt + " " + " ".join(history)
                if history and system_prompt
                else " ".join(history)
                if history
                else system_prompt
            )

            self.prompt = combined_text
        else:
            self.prompt = self._session_context + " " + self.prompt

        return await super().to_request_body(effective_model_name, max_tokens, ignore_eos, streaming)

    def update_inference_info(self, inference_info: InferenceInfo) -> None:
        inference_info.extra_info["user_session"] = self.user_session_id
        # The session whose turn this request holds, when it holds one: after a later
        # stage re-primes the id, the id resolves to a different session.
        session = self._held_session or self.user_session
        inference_info.extra_info["chat_round"] = session._current_round

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        inference_info = await super().process_response(response, config, tokenizer)
        self.update_inference_info(inference_info)
        # The response text continues the prompt as generated, including any leading space.
        # Adding a separator puts a token the server never generated into the next turn.
        self._end_turn(self.prompt + self.model_response)
        return inference_info

    def on_completion(self, info: InferenceInfo) -> None:
        # The mock client completes a request without a response, so it never reaches
        # process_response. End the turn here with the empty response the mock stands
        # for; otherwise the session's next turn waits forever. Only the mock client
        # calls this. Subclasses that hold the turn longer in process_response
        # (conversation replay's tool_call_latency_sec) do not do so here.
        self.update_inference_info(info)
        self._end_turn(self.prompt + self.model_response)

    async def process_failure(
        self,
        response: Optional[ClientResponse],
        config: APIConfig,
        tokenizer: Optional[CustomTokenizer],
        exception: Exception,
        lora_adapter: Optional[str] = None,
    ) -> Optional[InferenceInfo]:
        # no response returned, use context from the last round
        inference_info = InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=0)))
        self.update_inference_info(inference_info)
        self._end_turn()
        return inference_info


class LocalTokenIdUserSession(LocalUserSession):
    """A session kept in token ids, for vLLM's /inference/v1/generate (#649).

    The conversation is the prefix's ids, then each finished turn's own ids followed by the ids the server
    generated for it. Nothing is decoded or re-tokenized, so a turn's prompt starts with exactly the ids the
    server read and generated on the turns before it.
    """

    def __init__(self, user_session_id: str, prefix_ids: Sequence[int] = (), max_model_len: Optional[int] = None) -> None:
        super().__init__(user_session_id, max_model_len=max_model_len)
        self.prefix_ids: List[int] = list(prefix_ids)
        # One entry per finished turn: its own ids as sent, then the ids generated for it.
        self.turn_ids: List[List[int]] = []

    @classmethod
    def get_instance(cls, user_session_id: str) -> "LocalTokenIdUserSession":
        session = cls._instances.get(user_session_id)
        if not isinstance(session, LocalTokenIdUserSession):
            # Not primed, as after a stage cleared the registry: start with no prefix, as a text session does.
            session = LocalTokenIdUserSession(user_session_id)
            cls._instances[user_session_id] = session
        return session


class UserSessionVLLMGenerateAPIData(VLLMGenerateAPIData):
    """One turn of a token-id session on vLLM's /inference/v1/generate.

    ``token_ids`` holds the turn's own ids until the request is built, then the whole prompt: the session's ids so
    far, then the turn's own. So turn N+1 sends exactly the ids turn N sent, then the ids generated for turn N,
    then its own.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    user_session_id: str = Field(exclude=True)
    target_round: int
    # The session whose turn this request holds, as on UserSessionCompletionAPIData.
    _held_session: Optional[LocalTokenIdUserSession] = PrivateAttr(default=None)
    # Where the turn's own ids start in the prompt sent.
    _turn_start: int = PrivateAttr(default=0)
    # How many of the session's oldest turns this request left out to fit max_model_len.
    _turns_left_out: int = PrivateAttr(default=0)

    @property
    def user_session(self) -> LocalTokenIdUserSession:
        return LocalTokenIdUserSession.get_instance(self.user_session_id)

    def _end_turn(self, generated: Optional[List[int]] = None) -> None:
        """Give the session's turn back. With ``generated``, the turn's own ids and these join the conversation, and
        the turns this request left out leave it.

        Does nothing unless this request holds the turn, so a request ends its turn once.
        """
        session = self._held_session
        if session is None:
            return
        self._held_session = None
        if generated is not None:
            del session.turn_ids[: self._turns_left_out]
            session.turn_ids.append(self.token_ids[self._turn_start :] + generated)
        session.release_turn()

    def on_request_finished(self) -> None:
        # Still holding the turn here means cancelled in flight or never completed: the conversation stays as it was.
        self._end_turn()

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        session = self.user_session
        await session.get_context(self.target_round)
        self._held_session = session
        turns = session.turn_ids
        self._turns_left_out = 0
        if session.max_model_len is not None:
            # The server counts these ids, so the prompt may use all of max_model_len that the request's max_tokens
            # leaves. The oldest turns go first, from this prompt only: they leave the session when the turn completes
            # (_end_turn), so a failed turn drops nothing. The prefix and the turn's own ids are not cut: if they alone
            # do not fit, the request goes as it is and the server refuses it.
            budget = session.max_model_len - (self.max_tokens or max_tokens)
            length = len(session.prefix_ids) + sum(map(len, turns)) + len(self.token_ids)
            while self._turns_left_out < len(turns) and length > budget:
                length -= len(turns[self._turns_left_out])
                self._turns_left_out += 1
        context = session.prefix_ids + [token_id for turn in turns[self._turns_left_out :] for token_id in turn]
        self._turn_start = len(context)
        self.token_ids = context + self.token_ids
        return await super().to_request_body(effective_model_name, max_tokens, ignore_eos, streaming)

    def update_inference_info(self, inference_info: InferenceInfo) -> None:
        inference_info.extra_info["user_session"] = self.user_session_id
        session = self._held_session or self.user_session
        inference_info.extra_info["chat_round"] = session._current_round

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        inference_info = await super().process_response(response, config, tokenizer, lora_adapter)
        self.update_inference_info(inference_info)
        self._end_turn(self.model_response_ids)
        return inference_info

    def on_completion(self, info: InferenceInfo) -> None:
        # The mock client completes a request without a response: the turn ends with no generated ids.
        self.update_inference_info(info)
        self._end_turn([])

    async def process_failure(
        self,
        response: Optional[ClientResponse],
        config: APIConfig,
        tokenizer: Optional[CustomTokenizer],
        exception: Exception,
        lora_adapter: Optional[str] = None,
    ) -> Optional[InferenceInfo]:
        # No response: the conversation stays as it was, as on UserSessionCompletionAPIData.
        inference_info = InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=0)))
        self.update_inference_info(inference_info)
        self._end_turn()
        return inference_info


class LocalResponsesUserSession(LocalUserSession):
    """A conversation on /v1/responses (#765): its messages, or the id of its last response when the server keeps them."""

    messages: Sequence[ChatMessage] = ()
    previous_response_id: Optional[str] = None
    context_tokens: int = 0


class UserSessionResponsesAPIData(ResponsesAPIData):
    """One turn of a conversation on /v1/responses.

    ``messages`` holds the turn's own message until the request is built, then what it sends: the whole conversation,
    or, when ``stateful``, only that message, chained on the last answered turn with ``previous_response_id``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    user_session_id: str = Field(exclude=True)
    target_round: int
    stateful: bool = False
    # The session whose turn this request holds, as on UserSessionCompletionAPIData.
    _held_session: Optional[LocalResponsesUserSession] = PrivateAttr(default=None)

    @property
    def user_session(self) -> LocalResponsesUserSession:
        session = LocalUserSession._instances.get(self.user_session_id)
        if not isinstance(session, LocalResponsesUserSession):
            session = LocalUserSession._instances[self.user_session_id] = LocalResponsesUserSession(self.user_session_id)
        return session

    def _end_turn(self, answer: Optional[str] = None, context_tokens: int = 0) -> None:
        """Give the session's turn back. With an ``answer``, the turn joins the conversation, now ``context_tokens`` long.

        Does nothing unless this request holds the turn, so a request ends its turn once.
        """
        session = self._held_session
        if session is None:
            return
        self._held_session = None
        # The turn goes back even if storing the answer raises, or the session's later turns would wait forever.
        try:
            if answer is not None:
                session.context_tokens = context_tokens
                if self.stateful:
                    session.previous_response_id = self._response_id
                else:
                    session.messages = [*self.messages, ChatMessage(role="assistant", content=answer)]
        finally:
            session.release_turn()

    def on_request_finished(self) -> None:
        self._end_turn()  # cancelled in flight or never completed

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        session = self.user_session
        await session.get_context(self.target_round)
        self._held_session = session
        if session.tokenizer is not None and session.max_model_len is not None:
            # The server cannot drop a stored conversation's oldest turns, so one that would outgrow max_model_len
            # starts over. So does a stateless one, which keeps the two modes comparable.
            turn_tokens = self._count_prompt_tokens(session.tokenizer) + (self.max_tokens or max_tokens)
            if session.context_tokens + turn_tokens + PROMPT_TOKEN_BUFFER > session.max_model_len:
                session.messages, session.previous_response_id, session.context_tokens = (), None, 0
        if session.previous_response_id is None and not session.messages:
            # In the user message, because vLLM drops a stored conversation's system messages.
            self.messages[0].content = f"{session.system_prompt}{self.messages[0].content}"
        self.messages = [*session.messages, *self.messages]
        body = await super().to_request_body(effective_model_name, max_tokens, ignore_eos, streaming)
        body["store"] = self.stateful
        if session.previous_response_id is not None:
            body["previous_response_id"] = session.previous_response_id
        return body

    def update_inference_info(self, inference_info: InferenceInfo) -> None:
        inference_info.extra_info["user_session"] = self.user_session_id
        inference_info.extra_info["chat_round"] = (self._held_session or self.user_session)._current_round

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        inference_info = await super().process_response(response, config, tokenizer, lora_adapter)
        metrics = inference_info.response_metrics
        assert metrics is not None  # ResponsesAPIData sets it for every answer
        raw_content = str(inference_info.extra_info.get("raw_response") or "")
        if self.stateful and self._response_id is None:
            raise InvalidResponseError("the response has no id for the next turn to chain on", raw_content)
        chained = self._held_session is not None and self._held_session.previous_response_id is not None
        if chained and usage_count(metrics.server_usage, "input_tokens") is None:
            # Only the server can count a conversation it keeps: this request holds one turn of it.
            raise InvalidResponseError("the response to a chained turn has no usage.input_tokens", raw_content)
        # The server's count first: it has the reasoning that no text shows.
        output_tokens = usage_count(metrics.server_usage, "output_tokens")
        if output_tokens is None:
            output_tokens = metrics.output_tokens
        self.update_inference_info(inference_info)
        self._end_turn(str(inference_info.extra_info["output_text"]), inference_info.input_tokens + output_tokens)
        return inference_info

    def on_completion(self, info: InferenceInfo) -> None:
        # The mock client gets no response and counts no tokens. The conversation is counted here, or it would grow past
        # max_model_len and never start over.
        self.update_inference_info(info)
        tokenizer = (self._held_session or self.user_session).tokenizer
        self._end_turn("", self._count_prompt_tokens(tokenizer) if tokenizer else 0)

    async def process_failure(
        self,
        response: Optional[ClientResponse],
        config: APIConfig,
        tokenizer: Optional[CustomTokenizer],
        exception: Exception,
        lora_adapter: Optional[str] = None,
    ) -> Optional[InferenceInfo]:
        inference_info = InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=0)))
        self.update_inference_info(inference_info)
        self._end_turn()
        return inference_info


# TODO: UserSessionChatAPIData need to be implemented
# class UserSessionChatAPIData(ChatCompletionAPIData):
#     ...
