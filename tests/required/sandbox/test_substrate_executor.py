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
"""SubstrateToolExecutor lifecycle and timing against the fake Substrate backend."""

import asyncio
import logging
from typing import List, Optional, Sequence, Tuple

import pytest

from inference_perf.apis.agent_gap import GapKind
from inference_perf.config.sandbox import FakeSubstrateConfig, SandboxConfig, SandboxType
from inference_perf.apis.agent_gap import AgentLlmMetrics
from inference_perf.sandbox import (
    GapContext,
    LlmCallContext,
    PlannedTool,
    ToolExecutionError,
    build_tool_executor,
    classify_gap,
    parse_planned_tools,
)
from inference_perf.sandbox.fake_backend import FakeSubstrateBackend
from inference_perf.sandbox.substrate_executor import ExecResult, SubstrateToolExecutor

# Latencies large enough to dominate scheduling noise, small enough to keep tests fast.
COLD_MS = 120.0
WARM_MS = 60.0
SUSPEND_MS = 20.0
UPLOAD_MS = 80.0
EXEC_MS = 10.0


FAKE = FakeSubstrateConfig(
    create_latency_ms=0,
    cold_resume_latency_ms=COLD_MS,
    warm_resume_latency_ms=WARM_MS,
    snapshot_capture_latency_ms=SUSPEND_MS,
    snapshot_upload_latency_ms=UPLOAD_MS,
    delete_latency_ms=0,
    exec_overhead_ms=EXEC_MS,
    jitter_fraction=0,
)

ONE_TOOL = (PlannedTool(name="Bash", start_sec=0.0, duration_sec=0.0),)


def _config(**overrides: object) -> SandboxConfig:
    return SandboxConfig.model_validate({"type": SandboxType.FAKE_SUBSTRATE, "fake": FAKE, **overrides})


def _executor(**overrides: object) -> Tuple[SubstrateToolExecutor, FakeSubstrateBackend]:
    executor = build_tool_executor(_config(**overrides), seed=1)
    assert isinstance(executor, SubstrateToolExecutor)
    assert isinstance(executor.backend, FakeSubstrateBackend)
    return executor, executor.backend


def _ctx(
    kind: GapKind,
    wait_sec: float = 0.0,
    session: str = "s0",
    event: str = "e",
    tools: Sequence[PlannedTool] = (),
) -> GapContext:
    return GapContext(session_id=session, event_id=event, wait_sec=wait_sec, gap_kind=kind, tools=tools)


async def _llm(
    executor: SubstrateToolExecutor,
    duration: float,
    predicted: Optional[float] = None,
    followed_by_tools: bool = True,
    session: str = "s0",
    event: str = "llm",
) -> Optional[AgentLlmMetrics]:
    """One LLM call of ``duration`` seconds, as the request hooks report it."""
    ctx = LlmCallContext(session_id=session, event_id=event, predicted_sec=predicted, followed_by_tools=followed_by_tools)
    executor.on_llm_start(ctx)
    await asyncio.sleep(duration)
    return executor.on_llm_end(ctx)


def _ops(backend: FakeSubstrateBackend) -> List[str]:
    return [op for op, _ in backend.calls]


class TestClassifyGap:
    @pytest.mark.parametrize(
        "has_pred,recorded,expected",
        [
            (False, None, GapKind.IDLE),  # session start: create and cold-wake before the first call
            (False, "tool", GapKind.IDLE),
            (True, "tool", GapKind.TOOL),
            (True, "idle", GapKind.IDLE),
            (True, None, GapKind.NONE),  # unclassified: replayed as a plain wait
            (True, "bogus", GapKind.NONE),
        ],
    )
    def test_classify(self, has_pred: bool, recorded: str, expected: GapKind) -> None:
        assert classify_gap(has_predecessors=has_pred, recorded_kind=recorded) == expected


class TestParsePlannedTools:
    def test_reads_the_attribute_and_clamps_negatives(self) -> None:
        tools = parse_planned_tools(
            [
                {"name": "Read", "start_sec": 0.0, "duration_sec": 0.0},
                {"name": "Bash", "start_sec": -1.0, "duration_sec": 1.5},
                "junk",
            ]
        )
        assert tools == [PlannedTool("Read", 0.0, 0.0), PlannedTool("Bash", 0.0, 1.5)]

    def test_missing_attribute_is_empty(self) -> None:
        assert parse_planned_tools(None) == []

    def test_non_numeric_timings_and_missing_name_fall_back(self) -> None:
        tools = parse_planned_tools([{"start_sec": "soon", "duration_sec": None}])
        assert tools == [PlannedTool("unknown", 0.0, 0.0)]


class TestSubstrateExecutor:
    async def test_first_idle_gap_creates_actor_and_cold_wakes(self) -> None:
        executor, backend = _executor()
        m = await executor.run_gap(_ctx(GapKind.IDLE))
        assert _ops(backend) == ["create", "resume"]
        assert m.actor is not None and m.actor.startswith("ip-")
        assert m.turn_index == 0 and m.cold is True
        assert m.actor_create_sec is not None
        assert m.actor_ready_sec is not None and m.actor_ready_sec >= COLD_MS / 1000 * 0.9
        # Freshly created actors are already suspended: nothing to suspend.
        assert m.suspend_sec is None
        assert m.actor_ready_start is not None and m.gap_end is not None and m.gap_end >= m.actor_ready_start

    async def test_tool_gap_runs_each_tool_at_its_offset_concurrently(self) -> None:
        executor, backend = _executor()
        await executor.run_gap(_ctx(GapKind.IDLE))
        tools = (PlannedTool("Read", 0.0, 0.0), PlannedTool("Bash", 0.05, 0.1), PlannedTool("Grep", 0.0, 0.1))
        m = await executor.run_gap(_ctx(GapKind.TOOL, wait_sec=0.15, tools=tools))
        assert _ops(backend)[-3:] == ["execute", "execute", "execute"]
        # Already running: no wake for the tools.
        assert m.actor_ready_sec is None and m.cold is None
        assert [t.name for t in m.tools] == ["Read", "Bash", "Grep"]
        for t in m.tools:
            assert t.exit_code == 0 and t.error is None
            assert t.tool_exec_sec is not None and t.tool_exec_sec >= t.duration_sec
            assert t.tool_exec_overhead_sec is not None
            assert t.tool_exec_overhead_sec == pytest.approx(t.tool_exec_sec - t.duration_sec)
            assert t.tool_exec_overhead_sec >= EXEC_MS / 1000 * 0.9
        # Concurrent, not serial: Bash ends at 0.05 + 0.1 (+overhead), well under the 0.2s serial sum.
        assert m.gap_end is not None and m.gap_end - m.gap_start < 0.2 + 3 * EXEC_MS / 1000

    async def test_gap_waits_out_the_recorded_length_after_the_tools(self) -> None:
        executor, _ = _executor()
        await executor.run_gap(_ctx(GapKind.IDLE))
        m = await executor.run_gap(_ctx(GapKind.TOOL, wait_sec=0.2, tools=ONE_TOOL))
        assert m.gap_end is not None and m.gap_end - m.gap_start >= 0.2 * 0.95

    async def test_tool_gap_without_tools_is_a_plain_wait(self) -> None:
        executor, backend = _executor()
        await executor.run_gap(_ctx(GapKind.IDLE))
        calls = len(backend.calls)
        m = await executor.run_gap(_ctx(GapKind.TOOL, wait_sec=0.02))
        assert len(backend.calls) == calls and m.tools == []

    async def test_later_idle_gap_suspends_then_warm_wakes_and_starts_a_turn(self) -> None:
        executor, backend = _executor()
        await executor.run_gap(_ctx(GapKind.IDLE))
        m = await executor.run_gap(_ctx(GapKind.IDLE, wait_sec=0.1))
        assert _ops(backend)[-2:] == ["suspend", "resume"]
        assert m.turn_index == 1 and m.cold is False
        assert m.suspend_sec is not None and m.suspend_sec >= SUSPEND_MS / 1000 * 0.9
        assert m.actor_ready_sec is not None and WARM_MS / 1000 * 0.9 <= m.actor_ready_sec < COLD_MS / 1000
        # The wake starts once the recorded idle time is over; suspend time is part of it.
        assert m.actor_ready_start is not None and m.actor_ready_start - m.gap_start >= 0.1 * 0.95

    async def test_turn_index_counts_idle_gaps_per_session(self) -> None:
        executor, _ = _executor()
        seen = []
        for kind in (GapKind.IDLE, GapKind.TOOL, GapKind.NONE, GapKind.IDLE, GapKind.TOOL):
            m = await executor.run_gap(_ctx(kind, tools=ONE_TOOL))
            seen.append(m.turn_index)
        other = await executor.run_gap(_ctx(GapKind.IDLE, session="s1"))
        assert seen == [0, 0, 0, 1, 1] and other.turn_index == 0

    async def test_no_suspend_between_turns_keeps_actor_running(self) -> None:
        executor, backend = _executor(actor={"suspend": {"between_turns": False}})
        await executor.run_gap(_ctx(GapKind.IDLE))
        m = await executor.run_gap(_ctx(GapKind.IDLE, wait_sec=0.01))
        assert "suspend" not in _ops(backend)
        assert m.actor_ready_sec is None and m.actor_ready_start is not None

    async def test_suspend_during_every_llm_call_makes_the_next_tool_gap_wake(self) -> None:
        executor, backend = _executor(actor={"suspend": {"during_llm": {"mode": "always", "prewarm": False}}})
        await executor.run_gap(_ctx(GapKind.IDLE))
        # LLM-time suspends: the actor is not woken at turn start but by its first tools.
        assert _ops(backend) == ["create"]
        await _llm(executor, duration=0.05, predicted=0.05, followed_by_tools=True)
        first = await executor.run_gap(_ctx(GapKind.TOOL, tools=ONE_TOOL))
        assert first.cold is True and _ops(backend)[-2:] == ["resume", "execute"]
        llm = await _llm(executor, duration=0.05, predicted=0.05, followed_by_tools=True)
        m = await executor.run_gap(_ctx(GapKind.TOOL, tools=ONE_TOOL))
        assert _ops(backend)[-4:] == ["execute", "suspend", "resume", "execute"]
        assert llm is not None and llm.suspend_requested and llm.suspend_sec is not None and llm.prewarm_sec is None
        assert m.cold is False
        assert m.actor_ready_sec is not None and m.actor_ready_sec >= WARM_MS / 1000 * 0.9

    @pytest.mark.parametrize("durability,expected_ms", [("async", SUSPEND_MS), ("sync", SUSPEND_MS + UPLOAD_MS)])
    async def test_snapshot_durability_sets_suspend_time(self, durability: str, expected_ms: float) -> None:
        executor, _ = _executor(actor={"suspend": {"snapshot_durability": durability}})
        await executor.run_gap(_ctx(GapKind.IDLE))
        m = await executor.run_gap(_ctx(GapKind.IDLE, wait_sec=0.0))
        assert m.suspend_sec is not None
        assert expected_ms / 1000 * 0.9 <= m.suspend_sec < (expected_ms + SUSPEND_MS) / 1000

    async def test_actor_ready_includes_waiting_for_background_sync_suspend(self) -> None:
        # A very short LLM call: its tools find the sync suspend still uploading and
        # wait for it before resuming.
        executor, _ = _executor(
            actor={"suspend": {"during_llm": {"mode": "always", "prewarm": False}, "snapshot_durability": "sync"}}
        )
        await executor.run_gap(_ctx(GapKind.IDLE))
        await _llm(executor, duration=0.0)
        await executor.run_gap(_ctx(GapKind.TOOL, tools=ONE_TOOL))
        await _llm(executor, duration=0.0)
        m = await executor.run_gap(_ctx(GapKind.TOOL, tools=ONE_TOOL))
        assert m.actor_ready_sec is not None
        assert m.actor_ready_sec >= (SUSPEND_MS + UPLOAD_MS + WARM_MS) / 1000 * 0.9
        # resume_sec is the ResumeActor call alone, without the wait for the suspend.
        assert m.resume_sec is not None and WARM_MS / 1000 * 0.9 <= m.resume_sec < (SUSPEND_MS + UPLOAD_MS) / 1000

    async def test_none_gap_touches_no_actor(self) -> None:
        executor, backend = _executor()
        m = await executor.run_gap(_ctx(GapKind.NONE))
        assert backend.calls == [] and m.actor is None

    async def test_one_actor_per_session_and_end_session_deletes_only_that_session(self) -> None:
        executor, backend = _executor()
        await executor.run_gap(_ctx(GapKind.IDLE, session="a"))
        await executor.run_gap(_ctx(GapKind.IDLE, session="a"))
        await executor.run_gap(_ctx(GapKind.IDLE, session="b"))
        names = {name for op, name in backend.calls if op == "create"}
        assert names == {executor.actor_name("a"), executor.actor_name("b")}
        await executor.end_session("a")
        assert [name for op, name in backend.calls if op == "delete"] == [executor.actor_name("a")]
        await executor.aclose()
        assert [name for op, name in backend.calls if op == "delete"][-1] == executor.actor_name("b")

    async def test_tool_failure_raises_with_per_tool_metrics(self) -> None:
        class BrokenRouter(FakeSubstrateBackend):
            async def execute(self, name: str, command: str, timeout_sec: float) -> ExecResult:
                raise RuntimeError("router 503")

        executor = SubstrateToolExecutor(_config(), BrokenRouter(FAKE), name="fake")
        await executor.run_gap(_ctx(GapKind.IDLE))
        with pytest.raises(ToolExecutionError) as err:
            await executor.run_gap(_ctx(GapKind.TOOL, tools=ONE_TOOL))
        metrics = err.value.metrics
        assert metrics is not None and metrics.error is not None and "router 503" in metrics.error
        assert metrics.tools[0].error is not None and "router 503" in metrics.tools[0].error


class _FailingBackend(FakeSubstrateBackend):
    """Fake backend whose chosen operations raise."""

    def __init__(self, fail: Sequence[str], exc: Optional[Exception] = None, exit_code: int = 0) -> None:
        super().__init__(FAKE)
        self.fail = set(fail)
        self.exc = exc if exc is not None else RuntimeError("boom")
        self.exit_code = exit_code

    async def create_actor(self, name: str) -> None:
        if "create" in self.fail:
            self.calls.append(("create", name))
            raise self.exc
        await super().create_actor(name)

    async def suspend_actor(self, name: str, synchronous: bool) -> None:
        if "suspend" in self.fail:
            self.calls.append(("suspend", name))
            raise self.exc
        await super().suspend_actor(name, synchronous)

    async def delete_actor(self, name: str) -> None:
        if "delete" in self.fail:
            self.calls.append(("delete", name))
            raise self.exc
        await super().delete_actor(name)

    async def execute(self, name: str, command: str, timeout_sec: float) -> ExecResult:
        result = await super().execute(name, command, timeout_sec)
        return ExecResult(exit_code=self.exit_code) if self.exit_code else result


def _failing(
    fail: Sequence[str] = (), exc: Optional[Exception] = None, exit_code: int = 0
) -> Tuple[SubstrateToolExecutor, _FailingBackend]:
    backend = _FailingBackend(fail, exc=exc, exit_code=exit_code)
    return SubstrateToolExecutor(_config(), backend, name="fake"), backend


class TestFailurePaths:
    async def test_backend_error_becomes_tool_execution_error_with_metrics(self) -> None:
        executor, _ = _failing(["create"])
        with pytest.raises(ToolExecutionError) as err:
            await executor.run_gap(_ctx(GapKind.IDLE))
        metrics = err.value.metrics
        assert metrics is not None and metrics.error == "RuntimeError: boom"
        assert metrics.gap_end is not None and metrics.actor == executor.actor_name("s0")

    async def test_tool_execution_error_from_backend_passes_through(self) -> None:
        executor, _ = _failing(["create"], exc=ToolExecutionError("already wrapped"))
        with pytest.raises(ToolExecutionError, match="already wrapped") as err:
            await executor.run_gap(_ctx(GapKind.IDLE))
        assert err.value.metrics is None

    async def test_cancelling_a_gap_propagates(self) -> None:
        executor, _ = _executor()
        task = asyncio.ensure_future(executor.run_gap(_ctx(GapKind.NONE, wait_sec=10)))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    async def test_cancelling_a_running_tool_propagates(self) -> None:
        executor, backend = _executor()
        await executor.run_gap(_ctx(GapKind.IDLE))
        task = asyncio.ensure_future(executor.run_gap(_ctx(GapKind.TOOL, tools=(PlannedTool("Bash", 0.0, 10.0),))))
        while "execute" not in _ops(backend):
            await asyncio.sleep(0.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    async def test_nonzero_exit_is_recorded_but_not_an_error(self) -> None:
        executor, _ = _failing(exit_code=2)
        await executor.run_gap(_ctx(GapKind.IDLE))
        m = await executor.run_gap(_ctx(GapKind.TOOL, tools=ONE_TOOL))
        assert m.error is None and m.tools[0].exit_code == 2 and m.tools[0].error is None

    async def test_failed_background_suspend_is_logged_and_the_actor_keeps_serving(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        backend = _FailingBackend(["suspend"])
        executor = SubstrateToolExecutor(
            _config(actor={"suspend": {"during_llm": {"mode": "always", "prewarm": False}}}), backend, name="fake"
        )
        await executor.run_gap(_ctx(GapKind.IDLE))
        await executor.run_gap(_ctx(GapKind.TOOL, tools=ONE_TOOL))
        await _llm(executor, duration=0.0)
        with caplog.at_level(logging.WARNING):
            m = await executor.run_gap(_ctx(GapKind.TOOL, tools=ONE_TOOL))
        assert "Background suspend of actor" in caplog.text
        # The suspend failed, so the actor is still running: no wake.
        assert m.actor_ready_sec is None and m.error is None

    async def test_failed_delete_is_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        executor, backend = _failing(["delete"])
        await executor.run_gap(_ctx(GapKind.IDLE))
        with caplog.at_level(logging.WARNING):
            await executor.end_session("s0")
        assert ("delete", executor.actor_name("s0")) in backend.calls
        assert "Failed to delete actor" in caplog.text

    async def test_actor_that_was_never_created_is_not_deleted(self) -> None:
        executor, backend = _failing(["create"])
        with pytest.raises(ToolExecutionError):
            await executor.run_gap(_ctx(GapKind.IDLE))
        await executor.end_session("s0")
        assert "delete" not in _ops(backend)

    async def test_keep_actors_when_delete_on_session_end_is_off(self) -> None:
        executor, backend = _executor(actor={"delete_on_session_end": False})
        await executor.run_gap(_ctx(GapKind.IDLE))
        await executor.end_session("s0")
        await executor.aclose()
        assert "delete" not in _ops(backend)


class TestBackgroundRelease:
    async def test_schedule_end_session_releases_actors_in_the_background(self) -> None:
        executor, backend = _executor()
        await executor.run_gap(_ctx(GapKind.IDLE))
        executor.schedule_end_session("s0")
        await executor.drain_background()
        assert [name for op, name in backend.calls if op == "delete"] == [executor.actor_name("s0")]

    async def test_drain_without_background_work_returns(self) -> None:
        executor, _ = _executor()
        await executor.drain_background()

    def test_schedule_end_session_needs_a_running_loop(self) -> None:
        executor, _ = _executor()
        with pytest.raises(RuntimeError):
            executor.schedule_end_session("s0")


class TestFakeBackend:
    async def test_lifecycle_rules(self) -> None:
        backend = FakeSubstrateBackend(FAKE)
        with pytest.raises(RuntimeError, match="not found"):
            await backend.resume_actor("nope")
        await backend.create_actor("a")
        with pytest.raises(RuntimeError, match="already exists"):
            await backend.create_actor("a")
        # Suspending an already-suspended actor is a no-op.
        await backend.suspend_actor("a", synchronous=False)
        # Executing on a suspended actor parks the request and resumes it.
        await backend.execute("a", "echo hi", timeout_sec=1)
        assert [op for op, _ in backend.calls] == ["resume", "create", "create", "suspend", "execute", "resume"]
        # Resuming a running actor reports it was not resumed.
        assert await backend.resume_actor("a") is False
        await backend.aclose()
        with pytest.raises(RuntimeError, match="not found"):
            await backend.delete_actor("a")


class TestFactory:
    def test_substrate_type_builds_the_ate_backend(self) -> None:
        from inference_perf.sandbox.ate_backend import AteSubstrateBackend

        cfg = SandboxConfig.model_validate(
            {"type": "substrate", "substrate": {"atespace": "bench", "actor_template": "python-runtime"}}
        )
        executor = build_tool_executor(cfg)
        assert isinstance(executor, SubstrateToolExecutor) and executor.name == "substrate"
        assert isinstance(executor.backend, AteSubstrateBackend)

    def test_unknown_type_is_rejected(self) -> None:
        cfg = _config()
        object.__setattr__(cfg, "type", "bogus")  # a type added to the enum but not to the factory
        with pytest.raises(ValueError, match="Unsupported sandbox type"):
            build_tool_executor(cfg)


class TestSuspendDuringLlm:
    """during_llm: suspend while LLM calls run, prewarm before their predicted end."""

    @staticmethod
    def _predicted(**overrides: object) -> Tuple[SubstrateToolExecutor, FakeSubstrateBackend]:
        return _executor(actor={"suspend": {"during_llm": {"mode": "predicted", "min_llm_sec": 0.1, **overrides}}})

    async def _first_turn(self, executor: SubstrateToolExecutor) -> None:
        await executor.run_gap(_ctx(GapKind.IDLE))
        await _llm(executor, duration=0.0, predicted=0.0)
        await executor.run_gap(_ctx(GapKind.TOOL, tools=ONE_TOOL))

    async def test_never_leaves_llm_calls_alone(self) -> None:
        executor, backend = _executor()
        await self._first_turn(executor)
        assert await _llm(executor, duration=0.0, predicted=10.0) is None
        assert "suspend" not in _ops(backend)

    async def test_short_predicted_call_keeps_the_actor_up(self) -> None:
        executor, backend = self._predicted(min_llm_sec=5)
        await self._first_turn(executor)
        llm = await _llm(executor, duration=0.02, predicted=1.0)
        assert llm is not None and not llm.suspend_requested and llm.predicted_sec == 1.0
        assert "suspend" not in _ops(backend)

    async def test_short_call_after_an_idle_gap_still_prewarms(self) -> None:
        executor, backend = self._predicted(min_llm_sec=5, prewarm_lead_sec=0.1)
        await self._first_turn(executor)
        await executor.run_gap(_ctx(GapKind.IDLE, wait_sec=0.01))  # suspended between turns
        llm = await _llm(executor, duration=0.3, predicted=0.3)
        m = await executor.run_gap(_ctx(GapKind.TOOL, tools=ONE_TOOL))
        # Not suspended for the call, but woken before the tools need the actor.
        assert llm is not None and not llm.suspend_requested and llm.prewarm_start is not None
        assert m.prewarmed is True and m.actor_ready_sec is None
        assert _ops(backend)[-3:] == ["suspend", "resume", "execute"]

    async def test_wake_at_turn_start_keeps_the_turn_start_wake(self) -> None:
        executor, backend = self._predicted(min_llm_sec=5, wake_at_turn_start=True)
        await self._first_turn(executor)
        idle = await executor.run_gap(_ctx(GapKind.IDLE, wait_sec=0.01))
        # Woken as the turn starts, like mode never; a short call then leaves it running.
        assert idle.actor_ready_sec is not None and _ops(backend)[-2:] == ["suspend", "resume"]
        llm = await _llm(executor, duration=0.05, predicted=1.0)
        m = await executor.run_gap(_ctx(GapKind.TOOL, tools=ONE_TOOL))
        assert llm is not None and not llm.suspend_requested and llm.prewarm_start is None
        assert m.actor_ready_sec is None and _ops(backend)[-1] == "execute"

    async def test_cancelled_prewarm_does_not_cancel_a_slow_suspend(self) -> None:
        executor, backend = self._predicted(min_llm_sec=0.01, prewarm_lead_sec=0.1)
        await self._first_turn(executor)
        backend.config = backend.config.model_copy(update={"snapshot_capture_latency_ms": 300})
        # The prewarm starts at once and waits on the suspend; the call ends first and cancels it.
        llm = await _llm(executor, duration=0.05, predicted=0.1)
        m = await executor.run_gap(_ctx(GapKind.TOOL, tools=ONE_TOOL))
        # The suspend still completed, and the tools waited for it, then resumed the actor.
        assert llm is not None and llm.suspend_requested and llm.prewarm_start is None
        assert m.actor_ready_sec is not None and m.actor_ready_sec >= 0.2
        assert _ops(backend)[-3:] == ["suspend", "resume", "execute"]

    async def test_short_call_without_a_prediction_wakes_at_once(self) -> None:
        executor, _ = self._predicted(prewarm_lead_sec=0.1)
        await executor.run_gap(_ctx(GapKind.IDLE))
        llm = await _llm(executor, duration=0.2, predicted=None)
        assert llm is not None and not llm.suspend_requested and llm.prewarm_start is not None

    async def test_prewarm_has_the_actor_up_when_the_tools_arrive(self) -> None:
        executor, backend = self._predicted(prewarm_lead_sec=0.15)
        await self._first_turn(executor)
        llm = await _llm(executor, duration=0.3, predicted=0.3)
        m = await executor.run_gap(_ctx(GapKind.TOOL, tools=ONE_TOOL))
        assert llm is not None and llm.suspend_sec is not None
        assert llm.prewarm_sec is not None and llm.prewarm_cold is False
        assert llm.actual_sec is not None and llm.actual_sec >= 0.3
        # The resume was done during the call: the tools did not wait.
        assert m.prewarmed is True and m.actor_ready_sec is None
        assert m.early_wake_sec is not None and m.early_wake_sec >= 0
        assert _ops(backend)[-3:] == ["suspend", "resume", "execute"]

    async def test_prewarm_not_yet_started_is_cancelled_when_the_call_ends_early(self) -> None:
        executor, backend = self._predicted()
        await self._first_turn(executor)
        llm = await _llm(executor, duration=0.05, predicted=5.0)
        m = await executor.run_gap(_ctx(GapKind.TOOL, tools=ONE_TOOL))
        assert llm is not None and llm.prewarm_start is None
        assert m.prewarmed is None and m.actor_ready_sec is not None
        assert _ops(backend).count("resume") == 2  # the first turn's wake and this one, no prewarm

    async def test_no_prewarm_when_the_response_leads_to_no_tools(self) -> None:
        executor, backend = self._predicted(prewarm_lead_sec=0.1)
        await self._first_turn(executor)
        llm = await _llm(executor, duration=0.2, predicted=0.2, followed_by_tools=False)
        assert llm is not None and llm.suspend_sec is not None and llm.prewarm_start is None
        assert _ops(backend)[-1] == "suspend"

    async def test_first_wake_of_a_session_can_be_prewarmed_cold(self) -> None:
        executor, _ = self._predicted(prewarm_lead_sec=0.1)
        await executor.run_gap(_ctx(GapKind.IDLE))
        llm = await _llm(executor, duration=0.4, predicted=0.4)
        assert llm is not None and llm.prewarm_cold is True

    async def test_prediction_error_perturbs_only_the_prediction(self) -> None:
        executor, _ = self._predicted(prediction_error=0.5)
        await self._first_turn(executor)
        llm = await _llm(executor, duration=0.0, predicted=10.0)
        assert llm is not None and llm.predicted_sec is not None
        assert 5.0 <= llm.predicted_sec <= 15.0 and llm.predicted_sec != 10.0

    async def test_actor_state_changes_are_reported_on_gaps_and_calls(self) -> None:
        executor, _ = self._predicted(prewarm_lead_sec=0.1)
        await self._first_turn(executor)
        first_wake = await executor.run_gap(_ctx(GapKind.TOOL, tools=ONE_TOOL))
        llm = await _llm(executor, duration=0.3, predicted=0.3)
        assert first_wake.actor_transitions == []  # already running
        assert llm is not None and [t.running for t in llm.actor_transitions] == [False, True]
        idle = await executor.run_gap(_ctx(GapKind.IDLE, wait_sec=0.01))
        assert [t.running for t in idle.actor_transitions] == [False]


class TestOneRequestPerTool:
    async def test_a_long_tool_is_one_execute_call(self) -> None:
        executor, backend = _executor()
        await executor.run_gap(_ctx(GapKind.IDLE))
        m = await executor.run_gap(_ctx(GapKind.TOOL, tools=(PlannedTool("Bash", 0.0, 0.05),)))
        assert _ops(backend).count("execute") == 1
        assert m.tools[0].tool_exec_sec is not None and m.tools[0].tool_exec_sec >= 0.05


class TestConfig:
    def test_substrate_type_requires_substrate_block(self) -> None:
        with pytest.raises(ValueError, match="sandbox.substrate is required"):
            SandboxConfig(type=SandboxType.SUBSTRATE)
        cfg = SandboxConfig.model_validate(
            {"type": "substrate", "substrate": {"atespace": "bench", "actor_template": "python-runtime"}}
        )
        assert cfg.substrate is not None and cfg.substrate.api.endpoint == "api.ate-system.svc:443"

    def test_nested_actor_block(self) -> None:
        cfg = SandboxConfig.model_validate(
            {
                "actor": {
                    "name_prefix": "bench",
                    "suspend": {
                        "between_turns": False,
                        "during_llm": {"mode": "predicted", "min_llm_sec": 2, "prewarm_lead_sec": 0.3},
                        "snapshot_durability": "sync",
                    },
                    "tool_call": {"timeout_sec": 5},
                    "delete_on_session_end": False,
                }
            }
        )
        llm = cfg.actor.suspend.during_llm
        assert llm.mode.value == "predicted" and llm.min_llm_sec == 2 and llm.prewarm and llm.prewarm_lead_sec == 0.3
        assert not cfg.actor.suspend.between_turns
        assert cfg.actor.suspend.snapshot_durability.value == "sync"

    def test_after_each_tool_call_is_replaced_by_during_llm(self) -> None:
        with pytest.raises(ValueError):
            SandboxConfig.model_validate({"actor": {"suspend": {"after_each_tool_call": True}}})

    def test_command_template_is_gone(self) -> None:
        with pytest.raises(ValueError):
            SandboxConfig.model_validate({"actor": {"tool_call": {"command_template": "true"}}})

    def test_actor_assignment_is_gone(self) -> None:
        with pytest.raises(ValueError):
            SandboxConfig.model_validate({"actor": {"assignment": {"default": "session"}}})
