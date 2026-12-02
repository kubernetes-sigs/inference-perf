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
"""Agent-session metrics from sandbox replay runs.

Built from the per-request ``agent_gap`` records:

- turns: a turn starts at a session's first request or at an idle gap and runs
  until the next idle gap. Its latency runs from the moment it needs the actor
  (end of the user's idle time) to the end of its last LLM call.
- per-session sandbox activity: counts and simple aggregates.
- the run summary: turn latency split into cold (first turn of a session) and
  warm turns, and the distributions of the sandbox's own overheads.
"""

from collections import defaultdict
from typing import Callable, Dict, List, Optional, Sequence, Tuple, TypedDict

from inference_perf.apis import RequestLifecycleMetric
from inference_perf.apis.agent_gap import (
    ActorReadySummary,
    AgentGapMetrics,
    AgentTurnMetric,
    SessionSandboxMetrics,
    ToolCallMetrics,
)


def _mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _tool_failed(tool: ToolCallMetrics) -> bool:
    return tool.error is not None or (tool.exit_code is not None and tool.exit_code != 0)


def _prewarm_hit(gap: AgentGapMetrics) -> bool:
    """The gap's tools found the actor already up from a prewarm and waited for nothing."""
    return bool(gap.prewarmed) and not gap.actor_ready_sec


def _gaps(requests: Sequence[RequestLifecycleMetric]) -> List[AgentGapMetrics]:
    return [r.info.agent_gap for r in requests if r.info.agent_gap is not None]


Interval = Tuple[float, float]


def actor_live_intervals(requests: Sequence[RequestLifecycleMetric]) -> Optional[List[Interval]]:
    """When the session's actor was running, from the recorded state changes.

    A running stretch starts when a resume begins and ends when a suspend
    finishes. One still open at the session's last request is closed there (the
    actor is deleted right after). None when no request ran on a sandbox.
    """
    transitions = []
    for r in requests:
        for record in (r.info.agent_gap, r.info.agent_llm):
            if record is not None:
                transitions.extend(record.actor_transitions)
    if not transitions:
        # A sandbox ran the session but its actor never started (e.g. no tool calls
        # under LLM-time suspends): no live time. None only without a sandbox.
        return [] if any(r.info.agent_gap is not None for r in requests) else None
    transitions.sort(key=lambda t: t.t)
    intervals: List[Interval] = []
    since: Optional[float] = None
    for t in transitions:
        if t.running and since is None:
            since = t.t
        elif not t.running and since is not None:
            intervals.append((since, t.t))
            since = None
    if since is not None:
        end = max((r.end_time for r in requests), default=since)
        intervals.append((since, max(end, since)))
    return intervals


def _merge(intervals: Sequence[Interval]) -> List[Interval]:
    merged: List[Interval] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _length(intervals: Sequence[Interval]) -> float:
    return sum(end - start for start, end in _merge(intervals))


def _overlap(intervals: Sequence[Interval], lo: float, hi: float) -> float:
    return sum(max(min(end, hi) - max(start, lo), 0.0) for start, end in _merge(intervals))


def _tool_intervals(gaps: Sequence[AgentGapMetrics]) -> List[Interval]:
    return [
        (t.exec_start, t.exec_start + t.tool_exec_sec)
        for g in gaps
        for t in g.tools
        if t.exec_start is not None and t.tool_exec_sec is not None
    ]


def compute_agent_turns(requests: Sequence[RequestLifecycleMetric]) -> Optional[List[AgentTurnMetric]]:
    """Group one session's requests into turns. None when no request carries an agent_gap."""
    by_turn: Dict[int, List[RequestLifecycleMetric]] = defaultdict(list)
    for r in requests:
        if r.info.agent_gap is not None:
            by_turn[r.info.agent_gap.turn_index].append(r)
    if not by_turn:
        return None
    live = actor_live_intervals(requests)
    turns: List[AgentTurnMetric] = []
    for turn_index in sorted(by_turn):
        group = by_turn[turn_index]
        group.sort(key=lambda r: (r.info.agent_gap.gap_start if r.info.agent_gap else r.start_time, r.start_time))
        first = group[0]
        first_gap = first.info.agent_gap
        assert first_gap is not None
        if first_gap.actor_ready_start is not None:
            start = first_gap.actor_ready_start
        elif first_gap.gap_end is not None:
            start = first_gap.gap_end
        else:
            start = first.start_time
        end = max(r.end_time for r in group)
        gaps = [r.info.agent_gap for r in group if r.info.agent_gap is not None]
        turns.append(
            AgentTurnMetric(
                turn_index=turn_index,
                cold=bool(first_gap.cold) if first_gap.cold is not None else turn_index == 0,
                turn_latency_sec=max(end - start, 0.0),
                success=all(r.error is None for r in group),
                actor_live_sec=_overlap(live, start, end) if live is not None else None,
                tool_busy_sec=_length(_tool_intervals(gaps)) if live is not None else None,
                exposed_wake_sec=sum(g.actor_ready_sec for g in gaps if g.actor_ready_sec is not None)
                if live is not None
                else None,
            )
        )
    return turns


def compute_session_sandbox(requests: Sequence[RequestLifecycleMetric]) -> Optional[SessionSandboxMetrics]:
    """One session's sandbox activity. None when no request carries an agent_gap."""
    gaps = _gaps(requests)
    if not gaps:
        return None
    actors: List[str] = []
    for g in gaps:
        if g.actor and g.actor not in actors:
            actors.append(g.actor)
    creates = [g.actor_create_sec for g in gaps if g.actor_create_sec is not None]
    wakes = [g for g in gaps if g.actor_ready_sec is not None]
    cold = [g.actor_ready_sec for g in wakes if g.cold and g.actor_ready_sec is not None]
    warm = [g.actor_ready_sec for g in wakes if not g.cold and g.actor_ready_sec is not None]
    suspends = [g.suspend_sec for g in gaps if g.suspend_sec is not None]
    tools = [t for g in gaps for t in g.tools]
    overheads = [t.tool_exec_overhead_sec for t in tools if t.error is None and t.tool_exec_overhead_sec is not None]
    live = actor_live_intervals(requests)
    live_sec = _length(live) if live is not None else None
    busy_sec = _length(_tool_intervals(gaps)) if live is not None else None
    llm = [r.info.agent_llm for r in requests if r.info.agent_llm is not None]
    return SessionSandboxMetrics(
        actors=actors,
        actor_create_sec=_mean(creates),
        num_wakes=len(wakes),
        actor_ready_sec=ActorReadySummary(cold=_mean(cold), warm_mean=_mean(warm), warm_max=max(warm) if warm else None),
        num_suspends=len(suspends),
        suspend_sec_mean=_mean(suspends),
        num_tool_calls=len(tools),
        tool_exec_overhead_sec_mean=_mean(overheads),
        tool_exec_overhead_sec_max=max(overheads) if overheads else None,
        num_tool_errors=sum(1 for t in tools if _tool_failed(t)),
        actor_live_sec=live_sec,
        tool_busy_sec=busy_sec,
        live_to_tool_ratio=(live_sec / busy_sec) if live_sec is not None and busy_sec else None,
        num_llm_suspends=sum(1 for m in llm if m.suspend_sec is not None),
        num_prewarms=sum(1 for m in llm if m.prewarm_sec is not None),
        num_prewarm_hits=sum(1 for g in gaps if _prewarm_hit(g)),
    )


Stats = Optional[Dict[str, float]]


class SplitStats(TypedDict):
    """A statistic over all samples, and over the cold and warm ones."""

    all: Stats
    cold: Stats
    warm: Stats


class SandboxSummary(TypedDict):
    actor_ready_sec: SplitStats
    suspend_sec: Stats
    actor_create_sec: Stats
    tool_exec_overhead_sec: Stats
    tool_error_rate: Optional[float]
    # Per turn with tools: actor live time / tool busy time; and its run-wide ratio.
    turn_live_to_tool_ratio: Stats
    live_to_tool_ratio: Optional[float]
    # Per turn: time tools (or the turn start) waited for the actor to wake.
    turn_exposed_wake_sec: Stats
    prewarm_hit_rate: Optional[float]


class AgentSessionSummary(TypedDict):
    num_turns: int
    num_turns_succeeded: int
    turn_latency_sec: SplitStats
    sandbox: SandboxSummary


def summarize_agent_session(
    turns: Sequence[AgentTurnMetric],
    gaps: Sequence[AgentGapMetrics],
    percentiles: List[float],
    summarize: Callable[[List[float], List[float]], Stats],
) -> AgentSessionSummary:
    """Aggregate turns and sandbox overheads across sessions."""
    ok = [t for t in turns if t.success]
    wakes = [g for g in gaps if g.actor_ready_sec is not None]

    def ready(selected: Sequence[AgentGapMetrics]) -> List[float]:
        return [g.actor_ready_sec for g in selected if g.actor_ready_sec is not None]

    tools = [t for g in gaps for t in g.tools]
    overheads = [t.tool_exec_overhead_sec for t in tools if t.error is None and t.tool_exec_overhead_sec is not None]
    with_tools = [t for t in turns if t.tool_busy_sec]
    live_total = sum(t.actor_live_sec or 0.0 for t in with_tools)
    busy_total = sum(t.tool_busy_sec or 0.0 for t in with_tools)
    # Tool gaps that found the actor down or prewarmed; a hit waited for nothing.
    prewarmable = [g for g in gaps if g.tools and (g.prewarmed or g.actor_ready_sec is not None)]
    return {
        "num_turns": len(turns),
        "num_turns_succeeded": len(ok),
        "turn_latency_sec": {
            "all": summarize([t.turn_latency_sec for t in ok], percentiles),
            "cold": summarize([t.turn_latency_sec for t in ok if t.cold], percentiles),
            "warm": summarize([t.turn_latency_sec for t in ok if not t.cold], percentiles),
        },
        "sandbox": {
            "actor_ready_sec": {
                "all": summarize(ready(wakes), percentiles),
                "cold": summarize(ready([g for g in wakes if g.cold]), percentiles),
                "warm": summarize(ready([g for g in wakes if not g.cold]), percentiles),
            },
            "suspend_sec": summarize([g.suspend_sec for g in gaps if g.suspend_sec is not None], percentiles),
            "actor_create_sec": summarize([g.actor_create_sec for g in gaps if g.actor_create_sec is not None], percentiles),
            "tool_exec_overhead_sec": summarize(overheads, percentiles),
            "tool_error_rate": (sum(1 for t in tools if _tool_failed(t)) / len(tools)) if tools else None,
            "turn_live_to_tool_ratio": summarize(
                [t.actor_live_sec / t.tool_busy_sec for t in with_tools if t.actor_live_sec is not None and t.tool_busy_sec],
                percentiles,
            ),
            "live_to_tool_ratio": (live_total / busy_total) if busy_total else None,
            "turn_exposed_wake_sec": summarize(
                [t.exposed_wake_sec for t in turns if t.exposed_wake_sec is not None], percentiles
            ),
            "prewarm_hit_rate": (sum(1 for g in prewarmable if _prewarm_hit(g)) / len(prewarmable)) if prewarmable else None,
        },
    }
