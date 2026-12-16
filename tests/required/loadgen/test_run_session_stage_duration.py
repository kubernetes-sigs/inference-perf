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
"""`duration` on a trace_session_replay stage: stopping on time, and accounting for it.

A stage could only be bounded by session count before this; the nearest time-based
option was ``timeout``, which is a failure mechanism, so an intended stop was recorded
as FAILED and the sessions in flight at the cutoff produced no lifecycle metric at all.
These tests pin the two halves of the fix: the stage stops on its own deadline and still
reports COMPLETED, and the sessions it cut short are recorded as truncated rather than
dropped.

``run_session_stage`` is driven directly with a scripted SessionGenerator and mock IPC —
no worker processes and no server. ``sleep`` is patched out so the dispatch loop spins
freely, which is how the existing timeout coverage keeps a wall-clock deadline fast; the
assertions are about ordering and status, never about exact timings, so a slow machine
makes these slower rather than flaky.
"""

import asyncio
import multiprocessing as mp
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from inference_perf.apis import (
    ErrorResponseInfo,
    InferenceInfo,
    LazyLoadInferenceAPIData,
    RequestLifecycleMetric,
    SessionLifecycleMetric,
    UnaryResponseMetrics,
)
from inference_perf.circuit_breaker.base import CircuitBreaker
from inference_perf.client.server_metrics.base import StageStatus
from inference_perf.config import (
    APIConfig,
    APIType,
    DataConfig,
    LoadConfig,
    LoadType,
    StopConditionConfig,
    TraceSessionReplayLoadStage,
)
from inference_perf.datagen import SessionGenerator
from inference_perf.loadgen.load_generator import LoadGenerator
from inference_perf.metrics import SessionMetricsCollector
from inference_perf.observability.context import StageContext
from pydantic import BaseModel
from inference_perf.observability.progress import STAGE_ELAPSED_BAR, STAGE_SESSIONS_BAR
from inference_perf.payloads import RequestMetrics, Text


class _IdTable:
    """`datagen._session_ids[i]`, resolved on demand so a replay index is always valid."""

    def __init__(self, gen: "ScriptedSessionGenerator") -> None:
        self._gen = gen

    def __getitem__(self, session_index: int) -> str:
        return self._gen._session_id(session_index)


class ScriptedSessionGenerator(SessionGenerator):
    """A corpus of trivial sessions whose completion the test controls.

    Each session holds one event and completes after ``polls_to_complete`` checks, so a
    stage makes steady progress without any real request being sent. ``activated`` records
    dispatch order, which is what the admission assertions read.
    """

    def __init__(
        self,
        num_sessions: int,
        polls_to_complete: Optional[int] = 2,
        cycling: bool = False,
        unbuildable_slots: Optional[set[int]] = None,
    ) -> None:
        """``polls_to_complete=None`` means no session ever finishes on its own.

        That is how a stage is held open until its deadline without depending on how fast
        the loop happens to spin: the pool fills to ``concurrent_sessions`` and stays full,
        so admission is capped by the pool rather than by throughput.

        ``cycling`` mirrors what a real replay generator does for a duration-bounded stage:
        an index past the corpus resolves to a further play of ``index % num_sessions``,
        named with the ``_dup{play}`` suffix the real generators use.
        """
        super().__init__(APIConfig(type=APIType.Chat), DataConfig(), None)
        self._num_sessions = num_sessions
        self._polls_to_complete = polls_to_complete
        self._cycling = cycling
        self.activated: List[str] = []
        self.cleaned_up: List[str] = []
        self._polls: Dict[str, int] = {}
        self._never_completes: set[str] = set()
        # Corpus slots whose graph fails to build, as a malformed trace does. The load
        # generator asks before dispatching and reads _session_ids on the skip path.
        self._unbuildable_slots = unbuildable_slots or set()
        self._session_ids = _IdTable(self)

    def is_session_buildable(self, session_index: int) -> bool:
        return (session_index % self._num_sessions) not in self._unbuildable_slots

    def supports_corpus_cycling(self) -> bool:
        return self._cycling

    def _session_id(self, session_index: int) -> str:
        if session_index < self._num_sessions:
            return f"s{session_index}"
        slot, play = session_index % self._num_sessions, session_index // self._num_sessions
        return f"s{slot}_dup{play}"

    def never_complete(self, session_id: str) -> None:
        """Keep one session active for the whole stage, so it is still running at the cutoff."""
        self._never_completes.add(session_id)

    # --- SessionGenerator surface ---------------------------------------

    def get_supported_apis(self) -> List[APIType]:
        return [APIType.Chat]

    def get_session_count(self) -> int:
        return self._num_sessions

    def get_session_info(self, session_index: int) -> Dict[str, Any]:
        session_id = self._session_id(session_index)
        return {
            "session_id": session_id,
            "file_path": f"{session_id}.json",
            "source_id": f"{session_id}.json",
            "session_index": session_index,
            "num_events": 1,
        }

    def get_session_event_indices(self, session_index: int) -> List[int]:
        return [0]

    def get_session_events(self, session_index: int) -> List[LazyLoadInferenceAPIData]:
        return [LazyLoadInferenceAPIData(data_index=session_index, preferred_worker_id=-1)]

    def activate_session(self, session_id: str) -> None:
        self.activated.append(session_id)
        self._polls[session_id] = 0

    def check_session_completed(self, session_id: str) -> bool:
        if self._polls_to_complete is None or session_id in self._never_completes:
            return False
        self._polls[session_id] = self._polls.get(session_id, 0) + 1
        return self._polls[session_id] >= self._polls_to_complete

    def get_session_state(self, session_id: str) -> Any:
        return None

    def build_session_metric(
        self, session_id: str, stage_id: int, start_time: float, end_time: float
    ) -> SessionLifecycleMetric:
        completed = session_id not in self._never_completes
        return SessionLifecycleMetric(
            session_id=session_id,
            stage_id=stage_id,
            file_path=f"{session_id}.json",
            start_time=start_time,
            end_time=end_time,
            duration_sec=end_time - start_time,
            num_events=1,
            num_events_completed=1 if completed else 0,
        )

    def cleanup_session(self, session_id: str) -> None:
        self.cleaned_up.append(session_id)


def _load_generator(datagen: SessionGenerator) -> tuple[LoadGenerator, SessionMetricsCollector]:
    collector = SessionMetricsCollector()
    config = LoadConfig(type=LoadType.TRACE_SESSION_REPLAY, stages=[], num_workers=1)
    return LoadGenerator(datagen, config, collector), collector


async def _run_stage(
    loadgen: LoadGenerator,
    stage: TraceSessionReplayLoadStage,
    stage_id: int = 0,
    progress_ctx: Any = None,
) -> MagicMock:
    """Drive one session stage with mock IPC. Returns the request queue for inspection."""
    request_queue = MagicMock()
    # Real shared counters: run_session_stage takes their locks.
    finished = mp.Value("i", 0)
    request_phase = mp.Event()

    # `sleep` patched so the dispatch loop spins instead of yielding for real time; the
    # stage's own deadline still comes from the wall clock.
    with patch("inference_perf.loadgen.load_generator.sleep", new_callable=AsyncMock):
        await loadgen.run_session_stage(
            stage_id,
            stage,
            request_queue,
            finished,
            request_phase,
            cancel_signal=None,
            progress_ctx=progress_ctx,
        )
    return request_queue


@pytest.mark.asyncio
async def test_duration_bounded_stage_completes_rather_than_fails(caplog: pytest.LogCaptureFixture) -> None:
    """A stage that stops on its own deadline is COMPLETED, not FAILED.

    This is the whole point of the field: `timeout` already stopped a stage on time, but
    recorded it as a failure, so an intended stop was indistinguishable from a fault.
    """
    datagen = ScriptedSessionGenerator(num_sessions=5000, polls_to_complete=None)
    loadgen, _ = _load_generator(datagen)
    stage = TraceSessionReplayLoadStage(concurrent_sessions=4, duration=0.2)

    with caplog.at_level("INFO"):
        await _run_stage(loadgen, stage)

    # Assert which exit fired, so the test cannot pass by the stage merely running out of
    # sessions before the deadline.
    assert "duration 0.2s reached" in caplog.text
    info = loadgen.stage_runtime_info[0]
    assert info.status == StageStatus.COMPLETED
    assert info.duration == 0.2


@pytest.mark.asyncio
async def test_no_session_is_admitted_after_the_deadline() -> None:
    """Nothing new starts once the deadline passes, so the stage stops offering load.

    Dispatch runs earlier in the loop than the exit check, so without the admission guard
    a session could be started just after the deadline only to be cut short at once.
    """
    # No session finishes on its own, so the pool fills to 4 and stays full: admission is
    # capped by the pool, and the stage can only end on its deadline.
    datagen = ScriptedSessionGenerator(num_sessions=5000, polls_to_complete=None)
    loadgen, _ = _load_generator(datagen)
    stage = TraceSessionReplayLoadStage(concurrent_sessions=4, duration=0.2)

    await _run_stage(loadgen, stage)

    assert datagen.activated == ["s0", "s1", "s2", "s3"]
    assert loadgen.stage_runtime_info[0].status == StageStatus.COMPLETED
    # Every session that started was accounted for and released.
    assert len(datagen.cleaned_up) == len(datagen.activated)


@pytest.mark.asyncio
async def test_sessions_running_at_the_deadline_are_recorded_as_truncated() -> None:
    """A session still running at the cutoff produces a metric marked truncated.

    Before this, session metrics were only built on completion, so the sessions in flight
    at the boundary produced nothing at all — and because a long session is likelier to be
    mid-flight at any instant, the ones lost were disproportionately the long ones.
    """
    datagen = ScriptedSessionGenerator(num_sessions=8)
    datagen.never_complete("s0")  # still running when the deadline lands
    loadgen, collector = _load_generator(datagen)
    stage = TraceSessionReplayLoadStage(concurrent_sessions=4, duration=0.2)

    await _run_stage(loadgen, stage)

    metrics = {m.session_id: m for m in collector.get_metrics()}
    assert "s0" in metrics, "a session cut short must still be reported"
    assert metrics["s0"].truncated is True
    # Sessions that finished normally are untouched.
    assert all(not m.truncated for sid, m in metrics.items() if sid != "s0")


@pytest.mark.asyncio
async def test_boundary_rows_carry_the_tfut_dispatch_anchor() -> None:
    """Rows recorded at the boundary get the same TFUT anchor as the in-loop path.

    `_compute_tfut` needs `dispatch_perf_counter`; without it the session reports
    `no_dispatch_anchor` and drops out of `tfut_sec`. That loses a valid observation,
    since a session's first user-facing event usually completes long before the deadline
    falls, and first-token latency is much of what a duration-bounded run measures.
    """
    datagen = ScriptedSessionGenerator(num_sessions=5000, polls_to_complete=None)
    loadgen, collector = _load_generator(datagen)
    stage = TraceSessionReplayLoadStage(concurrent_sessions=4, duration=0.2)

    await _run_stage(loadgen, stage)

    metrics = collector.get_metrics()
    assert metrics, "the boundary rows must be recorded at all"
    assert all(m.dispatch_perf_counter is not None for m in metrics)


@pytest.mark.asyncio
async def test_boundary_rows_end_at_the_stage_boundary_not_after_teardown() -> None:
    """A session cut short is stamped with the end of the load window, not the current time.

    Teardown waits on every in-flight request, so reading the clock while recording these
    rows would stretch the span `summarize_sessions` divides by for `sessions_per_second`
    by up to the whole grace. A session that finishes during teardown is the other case: it
    ends when its own last event did (see the real-duration test below).
    """
    datagen = ScriptedSessionGenerator(num_sessions=5000, polls_to_complete=None)
    loadgen, collector = _load_generator(datagen)
    stage = TraceSessionReplayLoadStage(concurrent_sessions=4, duration=0.2)

    await _run_stage(loadgen, stage)

    stage_end = loadgen.stage_runtime_info[0].end_time
    metrics = collector.get_metrics()
    assert metrics
    # Exactly the stage boundary, not merely close to it: both come from the same stamp.
    assert all(m.end_time == stage_end for m in metrics)


@pytest.mark.asyncio
async def test_completed_sessions_are_not_marked_truncated() -> None:
    """A stage that runs its corpus out before the deadline truncates nothing."""
    datagen = ScriptedSessionGenerator(num_sessions=4)
    loadgen, collector = _load_generator(datagen)
    # Generous window: all four sessions finish well inside it.
    stage = TraceSessionReplayLoadStage(concurrent_sessions=4, duration=30)

    await _run_stage(loadgen, stage)

    metrics = collector.get_metrics()
    assert len(metrics) == 4
    assert all(not m.truncated for m in metrics)
    assert loadgen.stage_runtime_info[0].status == StageStatus.COMPLETED


@pytest.mark.asyncio
async def test_cycling_runs_the_full_window_on_a_corpus_too_small_for_it() -> None:
    """A generator that can cycle keeps the stage running past the end of its corpus.

    Without this, `duration` is only honest when the operator has sized the corpus by hand:
    a three-session corpus would end the stage in milliseconds and still report COMPLETED
    for a window it never ran.
    """
    datagen = ScriptedSessionGenerator(num_sessions=3, cycling=True)
    loadgen, _ = _load_generator(datagen)
    stage = TraceSessionReplayLoadStage(concurrent_sessions=2, duration=0.2)

    await _run_stage(loadgen, stage)

    # More sessions dispatched than the corpus holds, so the window was filled by replaying.
    assert len(datagen.activated) > 3
    assert loadgen.stage_runtime_info[0].status == StageStatus.COMPLETED


@pytest.mark.asyncio
async def test_cycled_sessions_get_distinct_replay_ids() -> None:
    """Each play of a source session runs under its own id.

    Session state, completion tracking and the prefix-cache marker are all keyed by id, so
    two plays sharing one would collide and the second would read as a cache hit on the
    first.
    """
    datagen = ScriptedSessionGenerator(num_sessions=2, cycling=True)
    loadgen, _ = _load_generator(datagen)
    stage = TraceSessionReplayLoadStage(concurrent_sessions=2, duration=0.2)

    await _run_stage(loadgen, stage)

    assert len(datagen.activated) == len(set(datagen.activated)), "replay ids must not repeat"
    assert datagen.activated[:2] == ["s0", "s1"]
    # Later plays carry the _dup suffix the real generators use to trigger the marker.
    assert any("_dup" in sid for sid in datagen.activated)


@pytest.mark.asyncio
async def test_a_generator_that_cannot_cycle_still_ends_when_its_corpus_does() -> None:
    """Cycling is opt-in: a generator that does not support it behaves exactly as before."""
    datagen = ScriptedSessionGenerator(num_sessions=3, cycling=False)
    loadgen, _ = _load_generator(datagen)
    stage = TraceSessionReplayLoadStage(concurrent_sessions=2, duration=60)

    await _run_stage(loadgen, stage)

    assert len(datagen.activated) == 3
    assert loadgen.stage_runtime_info[0].status == StageStatus.COMPLETED


@pytest.mark.asyncio
async def test_skip_message_says_why_a_replayable_corpus_still_ran_out(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A skipped stage must not blame the trace files when the files are fine.

    Only a duration-bounded stage replays the corpus, so a stage bounded by num_sessions
    stops at the end of it even on a generator that could carry on. The old wording -- "no
    sessions remaining in trace files" -- sends the reader to check their corpus, when what
    ran out is the count this stage was given.
    """
    datagen = ScriptedSessionGenerator(num_sessions=3, cycling=True)
    loadgen, _ = _load_generator(datagen)

    await _run_stage(loadgen, TraceSessionReplayLoadStage(concurrent_sessions=2, num_sessions=3), stage_id=0)
    assert loadgen._session_cursor == 3, "precondition: the first stage consumed the corpus"

    with caplog.at_level("WARNING"):
        await _run_stage(loadgen, TraceSessionReplayLoadStage(concurrent_sessions=2, num_sessions=1), stage_id=1)

    assert "this generator can replay its corpus, but only a duration-bounded stage does" in caplog.text
    assert "trace files" not in caplog.text


@pytest.mark.asyncio
async def test_non_cycling_generator_keeps_the_plain_skip_message(caplog: pytest.LogCaptureFixture) -> None:
    """Guard: with nothing left to replay, running out of corpus is the honest reason."""
    datagen = ScriptedSessionGenerator(num_sessions=3, cycling=False)
    loadgen, _ = _load_generator(datagen)

    await _run_stage(loadgen, TraceSessionReplayLoadStage(concurrent_sessions=2, num_sessions=3), stage_id=0)

    with caplog.at_level("WARNING"):
        await _run_stage(loadgen, TraceSessionReplayLoadStage(concurrent_sessions=2, num_sessions=1), stage_id=1)

    assert "no sessions remaining in trace files" in caplog.text


@pytest.mark.asyncio
async def test_cursor_advances_only_by_sessions_actually_consumed() -> None:
    """The session cursor must not skip sessions the stage never started.

    The cursor used to advance by the planned slice up front, which was right when a stage
    always ran its whole slice. A duration-bounded stage stops early, so pre-advancing
    would silently burn the remainder and the next stage would start too far in.
    """
    datagen = ScriptedSessionGenerator(num_sessions=5000, polls_to_complete=None)
    loadgen, _ = _load_generator(datagen)
    stage = TraceSessionReplayLoadStage(concurrent_sessions=4, duration=0.2)

    await _run_stage(loadgen, stage)

    # Only the 4 sessions the pool admitted are consumed; the other 4996 remain for the
    # next stage. Pre-advancing would have left the cursor at 5000.
    assert loadgen._session_cursor == 4
    assert loadgen._session_cursor == len(datagen.activated)


@pytest.mark.asyncio
async def test_cursor_still_covers_the_whole_slice_when_the_stage_runs_out() -> None:
    """Without duration, the cursor lands exactly where it did before this change."""
    datagen = ScriptedSessionGenerator(num_sessions=5)
    loadgen, _ = _load_generator(datagen)
    stage = TraceSessionReplayLoadStage(concurrent_sessions=2, num_sessions=5)

    await _run_stage(loadgen, stage)

    assert loadgen._session_cursor == 5


@pytest.mark.asyncio
async def test_short_corpus_warns_that_the_window_was_not_met(caplog: pytest.LogCaptureFixture) -> None:
    """Running out of corpus before the deadline is reported, not silently accepted.

    The stage still succeeded — nothing failed — but it measured a shorter window than was
    asked for, which would otherwise be invisible.
    """
    datagen = ScriptedSessionGenerator(num_sessions=3)
    loadgen, _ = _load_generator(datagen)
    stage = TraceSessionReplayLoadStage(concurrent_sessions=2, duration=60)

    with caplog.at_level("WARNING"):
        await _run_stage(loadgen, stage)

    assert "corpus exhausted" in caplog.text
    assert loadgen.stage_runtime_info[0].status == StageStatus.COMPLETED


@pytest.mark.asyncio
async def test_stage_without_duration_is_unchanged() -> None:
    """A count-bounded stage behaves exactly as before: no duration, no truncation."""
    datagen = ScriptedSessionGenerator(num_sessions=6)
    loadgen, collector = _load_generator(datagen)
    stage = TraceSessionReplayLoadStage(concurrent_sessions=3, num_sessions=6)

    await _run_stage(loadgen, stage)

    info = loadgen.stage_runtime_info[0]
    assert info.status == StageStatus.COMPLETED
    assert info.duration is None
    assert len(collector.get_metrics()) == 6
    assert all(not m.truncated for m in collector.get_metrics())


@pytest.mark.asyncio
async def test_a_corpus_where_nothing_builds_fails_instead_of_spinning(caplog: pytest.LogCaptureFixture) -> None:
    """A corpus with no buildable session must stop the stage, not replay its way to the deadline.

    A session that fails to build never enters the pool, so it never counts against
    concurrent_sessions -- which means it does not slow admission down at all. With a fixed
    corpus that is harmless: the stage skips its slice and ends. While cycling there is
    always another index, so the loop skips as fast as the process can go for the whole
    window, growing the generator's index tables the entire time and admitting nothing.
    Measured at ~115k indices in 0.05s, which is ~4 billion over a 30-minute stage.
    """
    datagen = ScriptedSessionGenerator(num_sessions=3, cycling=True, unbuildable_slots={0, 1, 2})
    loadgen, _ = _load_generator(datagen)

    with caplog.at_level("ERROR"):
        await _run_stage(loadgen, TraceSessionReplayLoadStage(concurrent_sessions=2, duration=30))

    assert datagen.activated == [], "nothing was buildable, so nothing should have started"
    # One pass over the corpus is enough to know; the bound is the corpus, not the deadline.
    assert loadgen._session_cursor <= 3 * 2
    assert loadgen.stage_runtime_info[0].status == StageStatus.FAILED
    assert "no session in the corpus could be built" in caplog.text


@pytest.mark.asyncio
async def test_one_buildable_session_is_enough_to_keep_cycling() -> None:
    """Guard: a partly broken corpus still runs. Only a wholly unbuildable one is fatal."""
    datagen = ScriptedSessionGenerator(num_sessions=3, polls_to_complete=None, cycling=True, unbuildable_slots={1, 2})
    loadgen, _ = _load_generator(datagen)

    await _run_stage(loadgen, TraceSessionReplayLoadStage(concurrent_sessions=2, duration=0.2))

    assert datagen.activated, "the buildable slot must still be replayed"
    assert all("s0" in sid for sid in datagen.activated)
    assert loadgen.stage_runtime_info[0].status == StageStatus.COMPLETED


@pytest.mark.asyncio
async def test_a_count_bounded_stage_that_times_out_also_reports_its_open_sessions() -> None:
    """Truncation reporting is not duration-only: any early exit strands sessions.

    A count-bounded stage with a ``timeout`` has always been able to stop with sessions in
    flight, and before this change those sessions produced no metric and no closed span —
    the run simply lost them. Recording them as truncated is a change to that existing
    behaviour, so it is pinned here rather than left to the duration tests.

    The status stays exceptional -- TIMED_OUT, as #786 made it -- because hitting a cap is a
    fault, unlike reaching a planned duration, which reports COMPLETED. What changed is only
    that the sessions cut off by it are now accounted for.
    """
    datagen = ScriptedSessionGenerator(num_sessions=8)
    datagen.never_complete("s0")
    loadgen, collector = _load_generator(datagen)
    # the deprecated timeout spelling folds into max_stage_duration at validation (#1124)
    stage = TraceSessionReplayLoadStage.model_validate({"concurrent_sessions": 4, "num_sessions": 8, "timeout": 0.2})

    await _run_stage(loadgen, stage)

    info = loadgen.stage_runtime_info[0]
    assert info.status == StageStatus.TIMED_OUT, "a timeout is still a fault, not a planned stop"
    assert info.duration is None, "no duration was configured"
    assert info.sessions_not_completed_active == 1, "the stranded session is counted once, as it is recorded once"

    metrics = {m.session_id: m for m in collector.get_metrics()}
    assert "s0" in metrics, "a session stranded by the timeout must still be reported"
    assert metrics["s0"].truncated is True
    assert metrics["s0"].success is None, "truncated sessions are neither a success nor a failure"


# --- progress reporting ---------------------------------------------------
#
# A cycling stage plans no session count, so the sessions bar would read "18/0" for its
# whole window. Its window is what it progresses towards, so it reports that instead.


class _OpenedBars:
    """Records which bars the stage opened, standing in for the progress display."""

    def __init__(self) -> None:
        self.opened: list[str] = []

    def open(self, spec: Any, **labels: str) -> MagicMock:
        self.opened.append(spec.name)
        return MagicMock()

    def refresh(self) -> None:
        pass


class _Observer:
    def __init__(self) -> None:
        self.started: list[StageContext] = []
        self.ended: list[StageContext] = []

    def on_stage_start(self, context: StageContext) -> None:
        self.started.append(context)

    def on_stage_end(self, context: StageContext) -> None:
        self.ended.append(context)


@pytest.mark.asyncio
async def test_duration_bounded_stage_reports_progress_against_its_window() -> None:
    datagen = ScriptedSessionGenerator(num_sessions=3, cycling=True)
    loadgen, _ = _load_generator(datagen)
    observer = _Observer()
    loadgen.stage_observer = observer
    bars = _OpenedBars()

    await _run_stage(loadgen, TraceSessionReplayLoadStage(concurrent_sessions=2, duration=0.3), progress_ctx=bars)

    assert bars.opened == [STAGE_ELAPSED_BAR.name]
    context = observer.started[0]
    assert context.planned_duration_seconds == 0.3
    elapsed = context.elapsed_seconds()
    # Read after the stage ended: capped at the window, never past it.
    assert elapsed == pytest.approx(0.3)


@pytest.mark.asyncio
async def test_count_bounded_stage_still_reports_progress_by_session_count() -> None:
    datagen = ScriptedSessionGenerator(num_sessions=4)
    loadgen, _ = _load_generator(datagen)
    observer = _Observer()
    loadgen.stage_observer = observer
    bars = _OpenedBars()

    await _run_stage(loadgen, TraceSessionReplayLoadStage(concurrent_sessions=2, num_sessions=4), progress_ctx=bars)

    assert bars.opened == [STAGE_SESSIONS_BAR.name]
    assert observer.started[0].planned_duration_seconds is None


class _CompletesDuringTeardown(ScriptedSessionGenerator):
    """No session finishes while the stage loop runs; all of them finish during teardown.

    This is the ordinary wind-down, not an edge case: a session's last request is in
    flight at the deadline and lands inside the teardown grace, so the check after
    teardown finds it complete.
    """

    def __init__(self, num_sessions: int) -> None:
        super().__init__(num_sessions=num_sessions, polls_to_complete=None)
        self.teardown_done = False
        # perf_counter at which each session's last event landed, as the worker records it.
        self.finished_at: Optional[float] = None

    def check_session_completed(self, session_id: str) -> bool:
        return self.teardown_done

    def session_end_perf_counter(self, session_id: str) -> Optional[float]:
        return self.finished_at


@pytest.mark.asyncio
async def test_sessions_finishing_during_teardown_are_not_counted_as_stranded() -> None:
    """The stranded-active count must agree with the truncated rows, which settle later.

    The count is taken while sessions are still winding down, but a session that finishes
    in the grace period gets a normal lifecycle row, not a truncated one. Reading the pool
    size pre-teardown therefore reports sessions as stranded that the report shows as
    completed, and `num_sessions` is derived from that count.
    """
    datagen = _CompletesDuringTeardown(num_sessions=5000)
    loadgen, collector = _load_generator(datagen)

    real_teardown = loadgen._teardown_stage

    async def _teardown(*args: Any, **kwargs: Any) -> Any:
        result = await real_teardown(*args, **kwargs)
        datagen.teardown_done = True  # the in-flight requests landed inside the grace
        return result

    loadgen._teardown_stage = _teardown  # type: ignore[method-assign]
    await _run_stage(loadgen, TraceSessionReplayLoadStage(concurrent_sessions=4, duration=0.2))

    recorded = collector.get_metrics()
    assert len(recorded) == 4, "all four sessions in the pool were recorded"
    assert [m.truncated for m in recorded] == [False] * 4, "none was cut short"
    assert loadgen.stage_runtime_info[0].sessions_not_completed_active == 0


@pytest.mark.asyncio
async def test_a_session_finishing_during_teardown_reports_its_real_duration() -> None:
    """A session that finishes in the grace ends when its last event did, not at the boundary.

    It completed, so it counts towards session_duration_sec. Stamping it with the stage
    boundary would report it as shorter than it took, by however far into the grace its
    last request landed. The real end comes from that session's own last event, so no time
    spent waiting on other sessions to drain can leak in either.
    """
    datagen = _CompletesDuringTeardown(num_sessions=5000)
    loadgen, collector = _load_generator(datagen)

    real_teardown = loadgen._teardown_stage

    async def _teardown(*args: Any, **kwargs: Any) -> Any:
        result = await real_teardown(*args, **kwargs)
        await asyncio.sleep(0.05)  # the last requests land a little way into the grace
        datagen.finished_at = time.perf_counter()
        datagen.teardown_done = True
        return result

    loadgen._teardown_stage = _teardown  # type: ignore[method-assign]
    await _run_stage(loadgen, TraceSessionReplayLoadStage(concurrent_sessions=4, duration=0.2))

    stage_end = loadgen.stage_runtime_info[0].end_time
    recorded = collector.get_metrics()
    assert len(recorded) == 4
    assert datagen.finished_at is not None
    for m in recorded:
        assert m.truncated is False
        assert m.dispatch_perf_counter is not None
        assert m.end_time > stage_end, "a grace-period completion must not be capped at the boundary"
        # Compared as durations: pytest.approx is relative, and on an epoch timestamp its
        # default tolerance is about half an hour, which would let any end time through.
        assert m.duration_sec == pytest.approx(datagen.finished_at - m.dispatch_perf_counter, abs=1e-6)
        assert m.end_time - m.start_time == pytest.approx(m.duration_sec, abs=1e-6)


class _FailsDuringTeardown(_CompletesDuringTeardown):
    """Each session's earlier request succeeded inside the stage; its last one fails in the grace.

    A failed session is still a terminal one, so check_session_completed() reports it
    finished. Its last successful event and its terminal time then differ: the session
    ran until the failure, not until the last thing that went right.
    """

    def __init__(self, num_sessions: int) -> None:
        super().__init__(num_sessions)
        self.succeeded_at: Optional[float] = None
        self.failed_at: Optional[float] = None

    def session_end_perf_counter(self, session_id: str) -> Optional[float]:
        # What the replay generator reports: the later of the last success and the failure.
        times = [t for t in (self.succeeded_at, self.failed_at) if t is not None]
        return max(times) if times else None

    def get_session_state(self, session_id: str) -> Any:
        return SimpleNamespace(failed=self.teardown_done)


class _RecordingOtel:
    """Stands in for the OTEL instrumentation and keeps each session span's end status."""

    trace_per_stage = False

    def __init__(self) -> None:
        self.ended: Dict[str, Optional[str]] = {}
        self.truncated: Dict[str, bool] = {}

    def start_session_span(self, session_id: str, session_info: Any, parent_ctx: Any) -> Any:
        return (session_id, None)

    def end_session_span(self, span: Any, error_msg: Optional[str] = None, *, truncated: bool = False) -> None:
        self.ended[span] = error_msg
        self.truncated[span] = truncated


# Four sessions stay active until a duration-bounded stage ends. Their lifecycle rows
# are truncated, and their OTel spans must carry that outcome without an error.
@pytest.mark.asyncio
async def test_sessions_truncated_at_the_boundary_do_not_end_otel_spans_as_errors() -> None:
    datagen = ScriptedSessionGenerator(num_sessions=5000, polls_to_complete=None)
    loadgen, collector = _load_generator(datagen)
    otel = _RecordingOtel()

    with patch("inference_perf.loadgen.load_generator.get_otel_instrumentation", return_value=otel):
        await _run_stage(loadgen, TraceSessionReplayLoadStage(concurrent_sessions=4, duration=0.2))

    recorded = collector.get_metrics()
    assert len(recorded) == 4
    assert all(metric.truncated for metric in recorded)
    assert set(otel.ended) == {metric.session_id for metric in recorded}
    assert all(error is None for error in otel.ended.values())
    assert all(otel.truncated.values())


@pytest.mark.asyncio
async def test_a_session_failing_during_teardown_ends_at_its_failure_and_reports_an_error() -> None:
    """A request that fails in the grace ends its session there, and the span says it failed.

    Taking the end from the last successful event would report the session as shorter
    than it ran, and since it is not truncated that short duration would enter
    session_duration_sec. Ending its span without an error would trace it as OK.
    """
    datagen = _FailsDuringTeardown(num_sessions=5000)
    loadgen, collector = _load_generator(datagen)
    otel = _RecordingOtel()

    real_teardown = loadgen._teardown_stage

    async def _teardown(*args: Any, **kwargs: Any) -> Any:
        result = await real_teardown(*args, **kwargs)
        datagen.succeeded_at = time.perf_counter()  # request A lands early in the grace
        await asyncio.sleep(0.05)
        datagen.failed_at = time.perf_counter()  # request B fails later in the grace
        datagen.teardown_done = True
        return result

    loadgen._teardown_stage = _teardown  # type: ignore[method-assign]
    with patch("inference_perf.loadgen.load_generator.get_otel_instrumentation", return_value=otel):
        await _run_stage(loadgen, TraceSessionReplayLoadStage(concurrent_sessions=4, duration=0.2))

    recorded = collector.get_metrics()
    assert len(recorded) == 4
    assert datagen.failed_at is not None and datagen.succeeded_at is not None
    for m in recorded:
        assert m.truncated is False
        assert m.dispatch_perf_counter is not None
        assert m.duration_sec == pytest.approx(datagen.failed_at - m.dispatch_perf_counter, abs=1e-6), (
            "a failed session ends at its failure, not its last success"
        )
        assert m.end_time - m.start_time == pytest.approx(m.duration_sec, abs=1e-6)
    assert set(otel.ended) == {m.session_id for m in recorded}
    assert all(status is not None for status in otel.ended.values()), "a failed session must not be traced as OK"
    assert not any(otel.truncated.values()), "a failed session must not be marked as deliberately truncated"


# --- stop_condition ----------------------------------------------------------


# A ScriptedSessionGenerator that reports one failed request to `loadgen` as each session in `fail_on` is activated,
# so a stop condition over `errors` can hold mid-stage. E.g. fail_on={"s1"} makes errors reach 1 when s1 starts.
class FailingSessionGenerator(ScriptedSessionGenerator):
    def __init__(self, num_sessions: int, fail_on: set[str]) -> None:
        super().__init__(num_sessions, polls_to_complete=None)
        self.fail_on = fail_on
        self.loadgen: Optional[LoadGenerator] = None

    def activate_session(self, session_id: str) -> None:
        super().activate_session(session_id)
        if session_id in self.fail_on and self.loadgen is not None:
            self.loadgen.observe_result(_failed_result())


# A stage-0 request that started 10ms ago and just timed out, on the perf_counter clock the monitor reads.
def _failed_result() -> RequestLifecycleMetric:
    now = time.perf_counter()
    return RequestLifecycleMetric(
        stage_id=0,
        scheduled_time=now - 0.01,
        start_time=now - 0.01,
        end_time=now,
        request_data="x",
        info=InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=1)), response_metrics=UnaryResponseMetrics(output_tokens=0)
        ),
        error=ErrorResponseInfo(error_type="TimeoutError", error_msg="timed out"),
    )


# A loadgen around FailingSessionGenerator(5000 sessions, fail_on), wired so the generator can report failures to it.
def _failing_load_generator(fail_on: set[str]) -> tuple[LoadGenerator, SessionMetricsCollector, FailingSessionGenerator]:
    datagen = FailingSessionGenerator(num_sessions=5000, fail_on=fail_on)
    loadgen, collector = _load_generator(datagen)
    datagen.loadgen = loadgen
    return loadgen, collector, datagen


# '(t >= 30) | (errors >= 1)' with 4 slots and a failure reported as s1 starts: the stage ends COMPLETED right away,
# well inside 5s, s2 and s3 are never admitted, s0 and s1 are recorded as truncated, and no shortfall is logged.
@pytest.mark.asyncio
async def test_measured_stop_condition_ends_the_stage_completed(caplog: pytest.LogCaptureFixture) -> None:
    loadgen, collector, datagen = _failing_load_generator(fail_on={"s1"})
    stage = TraceSessionReplayLoadStage(concurrent_sessions=4, stop_condition="(t >= 30) | (errors >= 1)")

    with caplog.at_level("INFO"):
        await _run_stage(loadgen, stage)

    assert datagen.activated == ["s0", "s1"]
    info = loadgen.stage_runtime_info[0]
    assert info.status == StageStatus.COMPLETED
    assert info.duration == 30.0
    assert info.stop_condition_met_at is not None and info.stop_condition_met_at < 30
    assert info.end_time - info.start_time < 5, "ended on the condition, not the 30s deadline"
    assert info.sessions_not_completed_active == 2
    assert all(m.truncated for m in collector.get_metrics())
    assert "stop condition '(t >= 30) | (errors >= 1)' held" in caplog.text
    assert "corpus exhausted" not in caplog.text
    assert loadgen._stop_monitor is None


# The object form's hold flows through: hold=2 on '(t >= 30) | (errors >= 1)' with failures as s1 and s2 start needs
# both, so s0 to s2 are admitted and s3 is not.
@pytest.mark.asyncio
async def test_stop_condition_hold_applies_on_session_stages() -> None:
    loadgen, _, datagen = _failing_load_generator(fail_on={"s1", "s2"})
    stage = TraceSessionReplayLoadStage(
        concurrent_sessions=4, stop_condition=StopConditionConfig(condition="(t >= 30) | (errors >= 1)", hold=2)
    )

    await _run_stage(loadgen, stage)

    assert datagen.activated == ["s0", "s1", "s2"]
    assert loadgen.stage_runtime_info[0].stop_condition_met_at is not None


# '(t >= 0.2) | (errors >= 1)' with no failures runs to its 0.2s deadline like duration=0.2: COMPLETED, the pool of
# 4 filled, and stop_condition_met_at None.
@pytest.mark.asyncio
async def test_unmet_measured_stop_condition_runs_to_its_deadline(caplog: pytest.LogCaptureFixture) -> None:
    loadgen, _, datagen = _failing_load_generator(fail_on=set())
    stage = TraceSessionReplayLoadStage(concurrent_sessions=4, stop_condition="(t >= 0.2) | (errors >= 1)")

    with caplog.at_level("INFO"):
        await _run_stage(loadgen, stage)

    assert "duration 0.2s reached" in caplog.text
    assert datagen.activated == ["s0", "s1", "s2", "s3"]
    info = loadgen.stage_runtime_info[0]
    assert info.status == StageStatus.COMPLETED
    assert info.duration == 0.2
    assert info.stop_condition_met_at is None


# stop_condition 't >= 0.2' and duration=0.2 run the same stage: both COMPLETE at the 0.2s deadline with the pool of 4
# filled, and neither builds a monitor, since nothing is measured.
@pytest.mark.asyncio
async def test_time_only_stop_condition_runs_like_duration() -> None:
    for stage in (
        TraceSessionReplayLoadStage(concurrent_sessions=4, duration=0.2),
        TraceSessionReplayLoadStage(concurrent_sessions=4, stop_condition="t >= 0.2"),
    ):
        datagen = ScriptedSessionGenerator(num_sessions=5000, polls_to_complete=None)
        loadgen, _ = _load_generator(datagen)
        assert loadgen._stop_monitor_for(0, stage) is None

        await _run_stage(loadgen, stage)

        assert datagen.activated == ["s0", "s1", "s2", "s3"]
        info = loadgen.stage_runtime_info[0]
        assert (info.status, info.duration, info.stop_condition_met_at) == (StageStatus.COMPLETED, 0.2, None)


# When a non-cycling corpus is already exhausted and a later session stage with a measured stop_condition
# skips via early return, self._stop_monitor must remain None rather than leaking the skipped stage's monitor.
@pytest.mark.asyncio
async def test_skipped_session_stage_with_measured_stop_condition_does_not_leak_monitor() -> None:
    datagen = ScriptedSessionGenerator(num_sessions=2, cycling=False)
    loadgen, _ = _load_generator(datagen)

    await _run_stage(loadgen, TraceSessionReplayLoadStage(concurrent_sessions=2, num_sessions=2), stage_id=0)
    await _run_stage(
        loadgen,
        TraceSessionReplayLoadStage(concurrent_sessions=2, stop_condition="(t >= 60) | (errors >= 1)"),
        stage_id=1,
    )
    assert loadgen._stop_monitor is None


# A breaker the test opens once a failed result has already met the stop condition.
class _FlagBreaker(CircuitBreaker):
    def __init__(self) -> None:
        self.name = "errors"
        self._open = False

    def feed(self, metric: BaseModel) -> None:
        return None

    def is_open(self) -> bool:
        return self._open

    def reset(self) -> None:
        self._open = False

    def trip(self) -> None:
        self._open = True


# Reports the stop reason read when the stage ends.
class _StopReasons:
    def __init__(self) -> None:
        self.reasons: list[Optional[str]] = []

    def on_stage_start(self, context: StageContext) -> None:
        return None

    def on_stage_end(self, context: StageContext) -> None:
        self.reasons.append(context.stop_reason())


# FailingSessionGenerator that, once s1's failure has met the condition, raises the interrupt or opens the breaker
# before the loop checks the condition again.
class _TripOnFailure(FailingSessionGenerator):
    def __init__(self, trip: str) -> None:
        super().__init__(num_sessions=5000, fail_on={"s1"})
        self.trip = trip
        self.breaker = _FlagBreaker()
        self.monitor_met = False

    def activate_session(self, session_id: str) -> None:
        super().activate_session(session_id)
        if session_id not in self.fail_on or self.loadgen is None or self.loadgen._stop_monitor is None:
            return
        self.monitor_met = self.loadgen._stop_monitor.met_at is not None
        if self.trip == "interrupt":
            self.loadgen.interrupt_sig = True
        else:
            self.breaker.trip()


# '(t >= 30) | (errors >= 1)' meets as s1 starts, and that same call raises the interrupt or opens the breaker.
# The next loop turn checks those before the condition, so the stage ends INTERRUPTED or FAILED with the monitor
# already met, and the recorded reason stays the abnormal status rather than stop_condition.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("trip", "status", "reason"),
    [("interrupt", StageStatus.INTERRUPTED, "interrupted"), ("breaker", StageStatus.FAILED, "failed")],
)
async def test_met_condition_does_not_override_an_abnormal_session_exit(trip: str, status: StageStatus, reason: str) -> None:
    datagen = _TripOnFailure(trip)
    observer = _StopReasons()
    loadgen = LoadGenerator(
        datagen,
        LoadConfig(type=LoadType.TRACE_SESSION_REPLAY, stages=[], num_workers=1),
        SessionMetricsCollector(),
        observer,
    )
    datagen.loadgen = loadgen
    loadgen.circuit_breakers.append(datagen.breaker)
    stage = TraceSessionReplayLoadStage(concurrent_sessions=4, stop_condition="(t >= 30) | (errors >= 1)")

    await _run_stage(loadgen, stage)

    info = loadgen.stage_runtime_info[0]
    assert datagen.monitor_met
    assert info.status == status
    assert (info.stop_condition_met_at, info.stop_condition_met_by) == (None, None)
    assert observer.reasons == [reason]
