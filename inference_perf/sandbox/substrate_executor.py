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
"""Run replay gaps on GKE Agent Substrate actors.

The executor owns the actor lifecycle policy (create, suspend on idle or while
an LLM call runs, wake or prewarm, execute, delete) and the timing; a SubstrateBackend performs the calls, either
against a real installation (AteSubstrateBackend) or an in-process fake.
"""

import asyncio
import hashlib
import logging
import random
import re
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from inference_perf.apis.agent_gap import ActorTransition, AgentGapMetrics, AgentLlmMetrics, GapKind, ToolCallMetrics
from inference_perf.config.sandbox import LlmSuspendMode, SandboxConfig, SnapshotDurability
from inference_perf.sandbox.base import GapContext, LlmCallContext, PlannedTool, ToolExecutionError, ToolExecutor

logger = logging.getLogger(__name__)

_NAME_UNSAFE = re.compile(r"[^a-z0-9-]+")


@dataclass(frozen=True)
class ExecResult:
    exit_code: int


class SubstrateBackend(ABC):
    """The Substrate operations the executor needs. Implementations must be async-safe."""

    @abstractmethod
    async def create_actor(self, name: str) -> None: ...

    @abstractmethod
    async def resume_actor(self, name: str) -> bool:
        """Resume the actor; return True if it was restored, False if it was already running."""

    @abstractmethod
    async def suspend_actor(self, name: str, synchronous: bool) -> None: ...

    @abstractmethod
    async def delete_actor(self, name: str) -> None: ...

    @abstractmethod
    async def execute(self, name: str, command: str, timeout_sec: float) -> ExecResult:
        """Run a command in the actor through the data plane; a suspended actor is resumed by the router."""

    @abstractmethod
    async def aclose(self) -> None: ...


@dataclass
class _LlmCall:
    """The LLM call a session is running, as the during_llm policy handles it."""

    event_id: str
    start: float
    metrics: AgentLlmMetrics
    prewarm: Optional["asyncio.Task[None]"] = None


@dataclass
class _ActorState:
    name: str
    session_id: str
    created: bool = False
    # CreateActor leaves an actor SUSPENDED, holding the template's golden snapshot.
    suspended: bool = True
    ever_resumed: bool = False
    inflight_tools: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    pending_suspend: Optional["asyncio.Task[Optional[float]]"] = None
    # A prewarm resume started during an LLM call and still in flight.
    pending_resume: Optional["asyncio.Task[None]"] = None
    # When the last prewarm finished, until a tool gap uses the actor.
    prewarmed_at: Optional[float] = None
    llm: Optional[_LlmCall] = None
    # State changes not yet reported on a gap or LLM call metric.
    transitions: List[ActorTransition] = field(default_factory=list)


def _now() -> float:
    return time.perf_counter()


class SubstrateToolExecutor(ToolExecutor):
    def __init__(self, config: SandboxConfig, backend: SubstrateBackend, name: str, seed: Optional[int] = None) -> None:
        super().__init__()
        self.config = config
        self.backend = backend
        self.name = name
        self._prefix = _NAME_UNSAFE.sub("-", config.actor.name_prefix.lower()).strip("-") or "ip"
        # Actor names must not collide across worker processes or runs.
        self._run_id = uuid.uuid4().hex[:6]
        self._actors: Dict[str, _ActorState] = {}
        # Current turn of each session; an idle gap starts the next one.
        self._turns: Dict[str, int] = {}
        self._llm_policy = config.actor.suspend.during_llm
        # With LLM-time suspends the actor is woken by its tools (or a prewarm), not at turn start,
        # unless wake_at_turn_start keeps the turn-start wake.
        self._wake_lazily = self._llm_policy.mode != LlmSuspendMode.NEVER and not self._llm_policy.wake_at_turn_start
        self._rng = random.Random(seed)

    def actor_name(self, session_id: str) -> str:
        digest = hashlib.sha1(session_id.encode("utf-8")).hexdigest()[:12]
        return f"{self._prefix}-{self._run_id}-{digest}"

    # ------------------------------------------------------------------ lifecycle

    async def _get_actor(self, ctx: GapContext, metrics: AgentGapMetrics) -> _ActorState:
        key = ctx.session_id
        actor = self._actors.get(key)
        if actor is None:
            actor = _ActorState(name=self.actor_name(key), session_id=ctx.session_id)
            self._actors[key] = actor
        metrics.actor = actor.name
        async with actor.lock:
            if not actor.created:
                t0 = _now()
                await self.backend.create_actor(actor.name)
                metrics.actor_create_sec = _now() - t0
                actor.created = True
        return actor

    async def _suspend(self, actor: _ActorState, llm: Optional[AgentLlmMetrics] = None) -> Optional[float]:
        async with actor.lock:
            if actor.suspended or actor.inflight_tools > 0 or not actor.created:
                return None
            t0 = _now()
            if llm is not None:
                llm.suspend_start = t0
            await self.backend.suspend_actor(
                actor.name, synchronous=self.config.actor.suspend.snapshot_durability == SnapshotDurability.SYNC
            )
            done = _now()
            actor.suspended = True
            actor.prewarmed_at = None
            actor.transitions.append(ActorTransition(t=done, running=False))
            if llm is not None:
                llm.suspend_sec = done - t0
            return done - t0

    async def _resume_locked(self, actor: _ActorState) -> float:
        """Resume a suspended actor (caller holds the lock); returns when the resume began."""
        t0 = _now()
        actor.transitions.append(ActorTransition(t=t0, running=True))
        await self.backend.resume_actor(actor.name)
        actor.suspended = False
        actor.ever_resumed = True
        return t0

    @staticmethod
    def _suspend_in_flight(actor: _ActorState) -> bool:
        return actor.pending_suspend is not None and not actor.pending_suspend.done()

    async def _await_pending_suspend(self, actor: _ActorState) -> None:
        task = actor.pending_suspend
        if task is None:
            return
        try:
            # Shielded: cancelling the waiter (e.g. a prewarm cancelled when its LLM
            # call ends) must not cancel the SuspendActor call mid-checkpoint; it
            # stays pending for the next waiter.
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.cancelled():
                raise
        except Exception as e:
            logger.warning("Background suspend of actor %s failed: %s", actor.name, e)
        if actor.pending_suspend is task:
            actor.pending_suspend = None

    async def _await_pending_resume(self, actor: _ActorState) -> None:
        task = actor.pending_resume
        if task is not None:
            actor.pending_resume = None
            try:
                await task
            except asyncio.CancelledError:
                if not task.cancelled():
                    raise
            except Exception as e:
                logger.warning("Prewarm of actor %s failed: %s", actor.name, e)

    async def _wake(self, actor: _ActorState, metrics: AgentGapMetrics, needed_at: Optional[float] = None) -> None:
        """Make the actor serve, recording the wake on metrics.

        The wake starts when the actor is needed (``needed_at``, default now):
        waiting out a background suspend or a prewarm still in flight is part of
        it. Leaves actor_ready_sec unset when the actor was already running.
        """
        ready_start = needed_at if needed_at is not None else _now()
        metrics.actor_ready_start = ready_start
        waited = any(t is not None and not t.done() for t in (actor.pending_suspend, actor.pending_resume))
        # A suspend holding the lock (seen by _get_actor) also kept the tools waiting.
        waited = waited or _now() - ready_start > 0.001
        await self._await_pending_suspend(actor)
        await self._await_pending_resume(actor)
        async with actor.lock:
            if not actor.suspended:
                if actor.prewarmed_at is not None:
                    metrics.prewarmed = True
                    metrics.early_wake_sec = max(ready_start - actor.prewarmed_at, 0.0)
                    actor.prewarmed_at = None
                if waited:
                    metrics.actor_ready_sec = _now() - ready_start
                return
            metrics.cold = not actor.ever_resumed
            t0 = await self._resume_locked(actor)
            done = _now()
            metrics.resume_sec = done - t0
            metrics.actor_ready_sec = done - ready_start

    @staticmethod
    def _drain_transitions(actor: _ActorState) -> List[ActorTransition]:
        drained, actor.transitions = actor.transitions, []
        return drained

    # ------------------------------------------------------------------ LLM calls

    def on_llm_start(self, ctx: LlmCallContext) -> None:
        if self._llm_policy.mode == LlmSuspendMode.NEVER:
            return
        actor = self._actors.get(ctx.session_id)
        if actor is None or not actor.created:
            return
        predicted = ctx.predicted_sec
        error = self._llm_policy.prediction_error
        if predicted is not None and error > 0:
            predicted *= 1.0 + self._rng.uniform(-error, error)
        call = _LlmCall(event_id=ctx.event_id, start=_now(), metrics=AgentLlmMetrics(predicted_sec=predicted))
        actor.llm = call
        if self._llm_policy.mode == LlmSuspendMode.PREDICTED and (
            predicted is None or predicted <= self._llm_policy.min_llm_sec
        ):
            # Too short to suspend for, but the actor may still be down from the
            # last idle gap (it is woken lazily): have it up before the tools.
            if actor.suspended or self._suspend_in_flight(actor):
                self._schedule_prewarm(actor, call, predicted or 0.0, ctx)
            return
        call.metrics.suspend_requested = True
        if not self._suspend_in_flight(actor):
            actor.pending_suspend = asyncio.get_running_loop().create_task(self._suspend(actor, call.metrics))
        if predicted is not None:
            self._schedule_prewarm(actor, call, predicted, ctx)

    def _schedule_prewarm(self, actor: _ActorState, call: _LlmCall, predicted: float, ctx: LlmCallContext) -> None:
        """Resume the actor ``prewarm_lead_sec`` before the call's predicted end, if tools follow it."""
        if not self._llm_policy.prewarm or not ctx.followed_by_tools:
            return
        delay = max(predicted - self._llm_policy.prewarm_lead_sec, 0.0)
        call.prewarm = asyncio.get_running_loop().create_task(self._prewarm(actor, call, delay))
        actor.pending_resume = call.prewarm

    async def _prewarm(self, actor: _ActorState, call: _LlmCall, delay: float) -> None:
        await asyncio.sleep(delay)
        await self._await_pending_suspend(actor)
        async with actor.lock:
            if not actor.suspended:
                return
            # Marked before the resume: once begun it is not cancelled (see on_llm_end).
            call.metrics.prewarm_start = _now()
            call.metrics.prewarm_cold = not actor.ever_resumed
            t0 = await self._resume_locked(actor)
            done = _now()
            call.metrics.prewarm_sec = done - t0
            actor.prewarmed_at = done

    def on_llm_end(self, ctx: LlmCallContext) -> Optional[AgentLlmMetrics]:
        actor = self._actors.get(ctx.session_id)
        if actor is None or actor.llm is None or actor.llm.event_id != ctx.event_id:
            return None
        call, actor.llm = actor.llm, None
        call.metrics.actual_sec = _now() - call.start
        if call.prewarm is not None and call.metrics.prewarm_start is None and not call.prewarm.done():
            # The call ended before the prewarm began its resume: the tools wake the actor.
            call.prewarm.cancel()
            if actor.pending_resume is call.prewarm:
                actor.pending_resume = None
        call.metrics.actor_transitions = self._drain_transitions(actor)
        return call.metrics

    # ------------------------------------------------------------------ gaps

    async def run_gap(self, ctx: GapContext) -> AgentGapMetrics:
        if ctx.gap_kind == GapKind.IDLE:
            self._turns[ctx.session_id] = self._turns.get(ctx.session_id, -1) + 1
        metrics = AgentGapMetrics(
            turn_index=max(self._turns.get(ctx.session_id, 0), 0),
            gap_kind=ctx.gap_kind,
            executor=self.name,
            trace_wait_sec=ctx.wait_sec,
            gap_start=_now(),
        )
        try:
            if ctx.gap_kind == GapKind.IDLE:
                await self._run_idle_gap(ctx, metrics)
            elif ctx.gap_kind == GapKind.TOOL and ctx.tools:
                await self._run_tool_gap(ctx, metrics)
            # Unclassified gaps, and tool gaps without recorded tools, keep the plain wait.
            await self._wait_rest_of_gap(ctx, metrics)
        except asyncio.CancelledError:
            raise
        except ToolExecutionError:
            raise
        except Exception as e:
            metrics.error = f"{type(e).__name__}: {e}"
            metrics.gap_end = _now()
            self._collect_transitions(ctx, metrics)
            raise ToolExecutionError(metrics.error, metrics) from e
        metrics.gap_end = _now()
        self._collect_transitions(ctx, metrics)
        if any(t.error is not None for t in metrics.tools):
            failed = next(t for t in metrics.tools if t.error is not None)
            metrics.error = f"tool {failed.name}: {failed.error}"
            raise ToolExecutionError(metrics.error, metrics)
        return metrics

    def _collect_transitions(self, ctx: GapContext, metrics: AgentGapMetrics) -> None:
        actor = self._actors.get(ctx.session_id)
        if actor is not None:
            metrics.actor_transitions = self._drain_transitions(actor)

    @staticmethod
    async def _wait_rest_of_gap(ctx: GapContext, metrics: AgentGapMetrics) -> None:
        remaining = ctx.wait_sec - (_now() - metrics.gap_start)
        if remaining > 0:
            await asyncio.sleep(remaining)

    async def _run_idle_gap(self, ctx: GapContext, metrics: AgentGapMetrics) -> None:
        actor = await self._get_actor(ctx, metrics)
        if self.config.actor.suspend.between_turns:
            await self._await_pending_suspend(actor)
            metrics.suspend_sec = await self._suspend(actor)
        # The user is idle for the rest of the recorded gap; suspend time counts toward it.
        await self._wait_rest_of_gap(ctx, metrics)
        if not self._wake_lazily:
            await self._wake(actor, metrics)

    async def _run_tool_gap(self, ctx: GapContext, metrics: AgentGapMetrics) -> None:
        """Wake the actor once, then run every recorded tool at its recorded offset, concurrently."""
        actor = await self._get_actor(ctx, metrics)
        # The tools need the actor from the start of the gap.
        await self._wake(actor, metrics, needed_at=metrics.gap_start)
        metrics.tools = [ToolCallMetrics(name=t.name, start_sec=t.start_sec, duration_sec=t.duration_sec) for t in ctx.tools]
        actor.inflight_tools += 1
        try:
            await asyncio.gather(
                *(
                    self._run_tool(actor, ctx, metrics.gap_start, planned, m)
                    for planned, m in zip(ctx.tools, metrics.tools, strict=True)
                )
            )
        finally:
            actor.inflight_tools -= 1

    async def _run_tool(
        self, actor: _ActorState, ctx: GapContext, gap_start: float, planned: PlannedTool, m: ToolCallMetrics
    ) -> None:
        delay = gap_start + planned.start_sec - _now()
        if delay > 0:
            await asyncio.sleep(delay)
        # One request per tool, held open for the whole recorded duration, as a
        # harness runs a long command. atenet-router's --route-timeout (default
        # 5m) and tool_call.timeout_sec must exceed the longest tool.
        command = f"sleep {planned.duration_sec:.3f}"
        t0 = _now()
        m.exec_start = t0
        try:
            result = await self.backend.execute(actor.name, command, self.config.actor.tool_call.timeout_sec)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            m.error = f"{type(e).__name__}: {e}"
            return
        finally:
            m.tool_exec_sec = _now() - t0
            m.tool_exec_overhead_sec = m.tool_exec_sec - planned.duration_sec
        m.exit_code = result.exit_code
        if result.exit_code != 0:
            logger.debug("Tool %s in actor %s exited %d (event %s)", planned.name, actor.name, result.exit_code, ctx.event_id)

    # ------------------------------------------------------------------ teardown

    async def _delete(self, actor: _ActorState) -> None:
        pending = actor.pending_resume
        if pending is not None and not pending.done():
            pending.cancel()
        await self._await_pending_resume(actor)
        await self._await_pending_suspend(actor)
        if not actor.created:
            return
        try:
            await self.backend.delete_actor(actor.name)
        except Exception as e:
            logger.warning("Failed to delete actor %s: %s", actor.name, e)

    async def end_session(self, session_id: str) -> None:
        self._turns.pop(session_id, None)
        if not self.config.actor.delete_on_session_end:
            return
        keys = [k for k, a in self._actors.items() if a.session_id == session_id]
        actors: List[_ActorState] = [self._actors.pop(k) for k in keys]
        await asyncio.gather(*(self._delete(a) for a in actors))

    async def aclose(self) -> None:
        await self.drain_background()
        actors = list(self._actors.values())
        self._actors.clear()
        if self.config.actor.delete_on_session_end:
            await asyncio.gather(*(self._delete(a) for a in actors))
        await self.backend.aclose()
