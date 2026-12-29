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
"""Validity rules for ``inference_perf.config.loadgen``.

Covers the per-stage validators (Standard / Concurrent / TraceSessionReplay)
and the cross-stage ``LoadConfig`` validator that ties stage shape to load
type and checks the MultiLoRA traffic split.
"""

import logging
import pickle
import warnings
from pathlib import Path

import pytest
from pydantic import ValidationError

from inference_perf.config import (
    BatchJobConfig,
    BatchLoadStage,
    ConcurrentLoadStage,
    LoadConfig,
    LoadType,
    MultiLoRAConfig,
    NamedStopCondition,
    StandardLoadStage,
    StageGenType,
    StopConditionConfig,
    SweepConfig,
    TraceSessionReplayLoadStage,
    read_config,
)


# --- StandardLoadStage ---------------------------------------------------


def test_standard_load_stage_valid() -> None:
    stage = StandardLoadStage(rate=10, duration=60)
    assert stage.rate == 10
    assert stage.duration == 60


def test_standard_load_stage_rejects_num_requests() -> None:
    with pytest.raises(ValueError, match="num_requests should not be set"):
        StandardLoadStage(rate=10, duration=60, num_requests=100)


def test_standard_load_stage_rejects_concurrency_level() -> None:
    with pytest.raises(ValueError, match="concurrency_level should not be set"):
        StandardLoadStage(rate=10, duration=60, concurrency_level=5)


# rate=-1 with duration=60 is rejected, and so is rate=10 with duration=0. rate=0 is legal: the stage sends nothing.
def test_standard_load_stage_requires_nonnegative_rate_and_positive_duration() -> None:
    with pytest.raises(ValidationError):
        StandardLoadStage(rate=-1, duration=60)
    with pytest.raises(ValidationError):
        StandardLoadStage(rate=10, duration=0)
    assert StandardLoadStage(rate=0, duration=60).expected_requests == 0


# The issue's example, three named stop_conditions under duration 600: the deadline is 600, the stage's
# condition is the entries joined by '|' with 't >= 600', and each entry keeps its name and hold, compiled
# against the deadline so 'errors >= 10' alone is valid.
def test_standard_load_stage_stop_conditions_named_rules() -> None:
    stage = StandardLoadStage(
        rate=40,
        duration=600,
        stop_conditions=[
            NamedStopCondition(
                name="ttft_slo_breach", condition="(t >= 30) & (quantile_over_time(0.99, ttft[30s]) > 2)", hold=3
            ),
            NamedStopCondition(name="stall_detected", condition="(in_flight > 0) & (since_last_completion > 30)"),
            NamedStopCondition(name="error_limit", condition="errors >= 10"),
        ],
    )
    assert stage.effective_duration == 600.0
    assert stage.predicate.raw == (
        "((t >= 30) & (quantile_over_time(0.99, ttft[30s]) > 2)) | ((in_flight > 0) & (since_last_completion > 30))"
        " | (errors >= 10) | (t >= 600)"
    )
    assert [(rule.name, rule.hold, rule.predicate.boundary) for rule in stage.stop_rules] == [
        ("ttft_slo_breach", 3, 600.0),
        ("stall_detected", 1, 600.0),
        ("error_limit", 1, 600.0),
    ]
    assert stage.stop_rules[2].predicate.measured_symbols == {"errors"}


# Without duration the earliest entry that holds on time alone is the deadline: 't >= 120' (named cap) and
# '(t >= 300) | (errors >= 3)' give 120, and the measured-only 'errors >= 5' is compiled against it.
def test_standard_load_stage_stop_conditions_deadline_from_entries() -> None:
    stage = StandardLoadStage(
        rate=10,
        stop_conditions=[
            NamedStopCondition(name="slow_errors", condition="(t >= 300) | (errors >= 3)"),
            NamedStopCondition(name="cap", condition="t >= 120"),
            NamedStopCondition(name="error_limit", condition="errors >= 5"),
        ],
    )
    assert stage.effective_duration == 120.0
    assert [rule.predicate.boundary for rule in stage.stop_rules] == [120.0, 120.0, 120.0]


# A duration shorter than every entry's own time bound is the deadline: duration 60 with an entry holding by
# 't >= 300' ends at 60.
def test_standard_load_stage_stop_conditions_duration_is_the_ceiling() -> None:
    stage = StandardLoadStage(
        rate=10, duration=60, stop_conditions=[NamedStopCondition(name="late", condition="(t >= 300) | (errors >= 3)")]
    )
    assert stage.effective_duration == 60.0


# stop_conditions with only measured-only entries and no duration has no deadline, and the error says so.
def test_standard_load_stage_stop_conditions_need_a_deadline() -> None:
    with pytest.raises(ValueError, match="stop_conditions needs a deadline"):
        StandardLoadStage(rate=10, stop_conditions=[NamedStopCondition(name="error_limit", condition="errors >= 10")])


# Two entries named 'errors' are rejected: the name is what the stage records as the stop reason.
def test_standard_load_stage_stop_conditions_unique_names() -> None:
    with pytest.raises(ValueError, match=r"names must be unique within a stage; repeated: \['errors'\]"):
        StandardLoadStage(
            rate=10,
            duration=60,
            stop_conditions=[
                NamedStopCondition(name="errors", condition="errors >= 10"),
                NamedStopCondition(name="errors", condition="errors >= 20"),
            ],
        )


# An entry named after a stop reason the run reports for a stage no entry ended ('duration', 'stop_condition',
# 'failed', 'timed_out', 'interrupted') is rejected, each with its own name in the error.
@pytest.mark.parametrize("name", ["duration", "stop_condition", "failed", "timed_out", "interrupted"])
def test_standard_load_stage_stop_conditions_reserve_stop_reasons(name: str) -> None:
    with pytest.raises(ValueError, match=f"cannot use the name '{name}'"):
        StandardLoadStage(rate=10, duration=60, stop_conditions=[NamedStopCondition(name=name, condition="errors >= 10")])


# stop_condition 't >= 60' together with a stop_conditions entry is rejected.
def test_standard_load_stage_stop_conditions_exclude_stop_condition() -> None:
    with pytest.raises(ValueError, match="stop_condition and stop_conditions cannot both be set"):
        StandardLoadStage(
            rate=10,
            stop_condition="t >= 60",
            stop_conditions=[NamedStopCondition(name="error_limit", condition="errors >= 10")],
        )


# An empty stop_conditions list is rejected by its length bound.
def test_standard_load_stage_stop_conditions_not_empty() -> None:
    with pytest.raises(ValidationError, match="at least 1 item"):
        StandardLoadStage(rate=10, duration=60, stop_conditions=[])


# 'errors >>= 3' under the name 'typo' fails to parse, and the error names it stop_conditions[typo].
def test_standard_load_stage_stop_conditions_parse_error_names_the_entry() -> None:
    with pytest.raises(ValueError, match=r"Could not parse stop_conditions\[typo\]"):
        StandardLoadStage(rate=1, duration=5, stop_conditions=[NamedStopCondition(name="typo", condition="errors >>= 3")])


# 'errors >= 5) & (t >= 10' under duration 60 is unbalanced. Wrapping it as
# '(errors >= 5) & (t >= 10) | (t >= 60.0)' would parse, so the error must name the user's text and not the wrap.
def test_standard_load_stage_stop_conditions_unbalanced_parentheses_rejected() -> None:
    with pytest.raises(ValueError, match=r"Could not parse stop_conditions\[error_limit\] 'errors >= 5\) & \(t >= 10'") as exc:
        StandardLoadStage(
            rate=10,
            duration=60,
            stop_conditions=[NamedStopCondition(name="error_limit", condition="errors >= 5) & (t >= 10")],
        )
    assert "t >= 60" not in str(exc.value)


# 'errors >= 5) | (t >= 10' beside 't >= 60' must fail on the user's text. Swallowing the parse error would take
# the deadline from the sibling (60) and drop the 10.
def test_standard_load_stage_stop_conditions_unbalanced_entry_is_not_repaired_by_a_sibling() -> None:
    with pytest.raises(ValueError, match=r"stop_conditions\[broken\]") as exc:
        StandardLoadStage(
            rate=10,
            stop_conditions=[
                NamedStopCondition(name="broken", condition="errors >= 5) | (t >= 10"),
                NamedStopCondition(name="cap", condition="t >= 60"),
            ],
        )
    assert "60.0" not in str(exc.value)


# Without duration, a syntax error on a later entry is that entry's error. It must not be hidden behind the
# first entry's missing-deadline message.
def test_standard_load_stage_stop_conditions_later_syntax_error_is_not_hidden() -> None:
    with pytest.raises(ValueError, match=r"Could not parse stop_conditions\[typo\]") as exc:
        StandardLoadStage(
            rate=10,
            stop_conditions=[
                NamedStopCondition(name="error_limit", condition="errors >= 10"),
                NamedStopCondition(name="typo", condition="errors >>= 3"),
            ],
        )
    assert "needs a deadline" not in str(exc.value)


# A name is a Prometheus reason label: a letter or digit, then letters, digits, '_', '.' or '-'.
# Whitespace, padding and a leading punctuation mark are rejected.
@pytest.mark.parametrize("name", ["   ", "\n", " duration ", "error_limit ", " duration", "-bad", "has space"])
def test_named_stop_condition_rejects_names_that_are_not_label_safe(name: str) -> None:
    with pytest.raises(ValidationError, match="String should match pattern"):
        NamedStopCondition(name=name, condition="errors >= 1")


# 'ttft_slo_breach', 'error.limit', 'a-b_c' and '1rule' match the name pattern.
@pytest.mark.parametrize("name", ["ttft_slo_breach", "error.limit", "a-b_c", "1rule"])
def test_named_stop_condition_accepts_label_safe_names(name: str) -> None:
    assert NamedStopCondition(name=name, condition="t >= 1").name == name


# 'avg_over_sent(ttft, 10, 30) > 1' reads 30 requests of a stage that sends 5 by its 5s deadline; the error names
# the entry stop_conditions[slow].
def test_standard_load_stage_stop_conditions_sent_bound_names_the_entry() -> None:
    with pytest.raises(ValueError, match=r"stop_conditions\[slow\] term 'avg_over_sent\(ttft, 10, 30\)'"):
        StandardLoadStage(
            rate=1, duration=5, stop_conditions=[NamedStopCondition(name="slow", condition="avg_over_sent(ttft, 10, 30) > 1")]
        )


# A single stop_condition is one rule named 'stop_condition' with its hold, on the stage's own predicate.
def test_standard_load_stage_single_stop_condition_is_one_rule() -> None:
    stage = StandardLoadStage(rate=10, stop_condition=StopConditionConfig(condition="(t >= 60) | (errors >= 1)", hold=2))
    assert [(rule.name, rule.hold, rule.predicate) for rule in stage.stop_rules] == [("stop_condition", 2, stage.predicate)]


# --- ConcurrentLoadStage -------------------------------------------------


def test_concurrent_load_stage_valid() -> None:
    stage = ConcurrentLoadStage(num_requests=100, concurrency_level=10)
    assert stage.num_requests == 100
    assert stage.concurrency_level == 10
    # rate/duration are filled at runtime, not by config.
    assert stage.rate is None
    assert stage.duration is None


def test_concurrent_load_stage_requires_positive_values() -> None:
    with pytest.raises(ValidationError):
        ConcurrentLoadStage(num_requests=0, concurrency_level=10)
    with pytest.raises(ValidationError):
        ConcurrentLoadStage(num_requests=100, concurrency_level=0)


# An integer level is a schedule that never changes: 10 -> initial 10, peak 10.
def test_concurrent_load_stage_integer_is_a_constant_schedule() -> None:
    stage = ConcurrentLoadStage(num_requests=100, concurrency_level=10)
    assert stage.concurrency_schedule.is_constant
    assert (stage.concurrency_schedule.initial, stage.peak_concurrency) == (10, 10)


# A quoted whole number is an integer level, not an expression: "4" loads as 4,
# the same as an unquoted 4.
def test_concurrent_load_stage_reads_a_quoted_whole_number_as_an_integer() -> None:
    stage = ConcurrentLoadStage(num_requests=100, concurrency_level="4")
    assert stage.concurrency_level == 4
    assert stage.concurrency_schedule.is_constant


# An expression is kept as written and compiled: 'floor(Min(1 + t/6, 64))' starts at
# 1 and peaks at 64.
def test_concurrent_load_stage_accepts_an_expression() -> None:
    stage = ConcurrentLoadStage(num_requests=100, concurrency_level="floor(Min(1 + t/6, 64))")
    assert stage.concurrency_level == "floor(Min(1 + t/6, 64))"
    assert not stage.concurrency_schedule.is_constant
    assert (stage.concurrency_schedule.initial, stage.peak_concurrency) == (1, 64)


# Expressions the schedule cannot run are config errors, with the schedule's
# own message: non-linear, unbounded, or below 1.
@pytest.mark.parametrize(
    "level, message",
    [
        ("Min(1 + t**2, 64)", "not piecewise linear"),
        ("floor(1 + t)", "grows without limit"),
        ("Min(1 + t/6, 64)", "not whole numbers"),
        ("floor(Max(0.5, 10 - t))", "falls below 1 at t=9"),
        ("Normal(10, 2)", "random variable"),
    ],
)
def test_concurrent_load_stage_rejects_unrunnable_expressions(level: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ConcurrentLoadStage(num_requests=100, concurrency_level=level)


# Pydantic does not re-validate on assignment, so the schedule must follow a
# reassigned level: 10 -> 'floor(Min(2 + t, 5))' gives initial 2 and peak 5.
def test_concurrent_load_stage_schedule_follows_reassignment() -> None:
    stage = ConcurrentLoadStage(num_requests=100, concurrency_level=10)
    stage.concurrency_level = "floor(Min(2 + t, 5))"
    assert (stage.concurrency_schedule.initial, stage.peak_concurrency) == (2, 5)


# A YAML config with an expression level loads through read_config.
# Input: a concurrent load block with concurrency_level 'floor(Min(1 + t/6, 64))'.
# Expected: the stage keeps the string and peaks at 64.
def test_concurrent_expression_loads_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "config.yml"
    path.write_text(
        "load:\n  type: concurrent\n  stages:\n    - num_requests: 200\n      concurrency_level: 'floor(Min(1 + t/6, 64))'\n"
    )
    stage = read_config(str(path)).load.stages[0]
    assert isinstance(stage, ConcurrentLoadStage)
    assert stage.concurrency_level == "floor(Min(1 + t/6, 64))"
    assert stage.peak_concurrency == 64


# ConcurrentLoadStage drops its compiled _schedule in __getstate__ and rebuilds it lazily after unpickling.
def test_concurrent_load_stage_pickles_cleanly() -> None:
    stage = ConcurrentLoadStage(num_requests=100, concurrency_level="floor(Min(1 + t/6, 64))")
    assert stage.peak_concurrency == 64
    restored = pickle.loads(pickle.dumps(stage))
    assert (restored.concurrency_schedule.initial, restored.peak_concurrency) == (1, 64)


# num_requests=5000 with stop_condition 't >= 60': the stage keeps its request count and gets a 60.0s deadline,
# with nothing measured.
def test_concurrent_load_stage_stop_condition_valid() -> None:
    stage = ConcurrentLoadStage(num_requests=5000, concurrency_level=32, stop_condition="t >= 60")
    assert stage.num_requests == 5000
    assert stage.effective_duration == 60.0
    assert stage.predicate is not None and not stage.predicate.measured_symbols


# Without a stop_condition the stage has no deadline, predicate or stop settings: it runs its request count.
def test_concurrent_load_stage_without_stop_condition_has_no_deadline() -> None:
    stage = ConcurrentLoadStage(num_requests=100, concurrency_level=10)
    assert (stage.stop_settings, stage.predicate, stage.effective_duration) == (None, None, None)


# A string holds once. The object form keeps the hold it sets, here 3, and compiles the same condition.
def test_concurrent_load_stage_stop_condition_object_form() -> None:
    condition = "(t >= 60) | (avg_over_last(error, 10) >= 1)"
    settings = StopConditionConfig(condition=condition, hold=3)
    as_string = ConcurrentLoadStage(num_requests=100, concurrency_level=10, stop_condition=condition)
    as_object = ConcurrentLoadStage(num_requests=100, concurrency_level=10, stop_condition=settings)
    assert as_string.stop_settings == StopConditionConfig(condition=condition, hold=1)
    assert as_object.stop_settings == settings
    assert as_object.effective_duration == as_string.effective_duration == 60.0


# 'errors >= 10' may never hold and 't < 60' stops holding at 60s. num_requests does not stand in for the missing
# deadline, so both are rejected, as on the other stages.
@pytest.mark.parametrize(
    ("condition", "reason"),
    [
        ("errors >= 10", "stop_condition 'errors >= 10' can only hold on measured values"),
        ("t < 60", r"stop_condition 't < 60' holds only on \[0, 60\)"),
    ],
)
def test_concurrent_load_stage_rejects_a_stop_condition_without_a_deadline(condition: str, reason: str) -> None:
    with pytest.raises(ValidationError, match=reason):
        ConcurrentLoadStage(num_requests=100, concurrency_level=10, stop_condition=condition)


# avg_over_sent(ttft, 0, 100) reads requests 0 to 99: a stage of 100 requests sends them all, one of 99 never does.
def test_concurrent_load_stage_stop_condition_sent_window_must_fit_num_requests() -> None:
    condition = "(t >= 60) | (avg_over_sent(ttft, 0, 100) > 2)"
    ConcurrentLoadStage(num_requests=100, concurrency_level=10, stop_condition=condition)
    with pytest.raises(ValidationError, match=r"reads requests up to 100, but the stage sends at most 99"):
        ConcurrentLoadStage(num_requests=99, concurrency_level=10, stop_condition=condition)


# The compiled condition is dropped on pickling and follows a reassigned one: 't >= 60' survives a round trip, and
# assigning 't >= 5' moves the deadline to 5.0.
def test_concurrent_load_stage_stop_condition_pickles_and_follows_reassignment() -> None:
    stage = ConcurrentLoadStage(num_requests=100, concurrency_level=10, stop_condition="t >= 60")
    restored = pickle.loads(pickle.dumps(stage))
    assert restored.effective_duration == 60.0
    restored.stop_condition = "t >= 5"
    assert restored.effective_duration == 5.0


# A YAML concurrent stage of 5000 requests with stop_condition 't >= 60' loads through read_config as a
# ConcurrentLoadStage with num_requests 5000 and a 60.0s deadline.
def test_concurrent_stop_condition_loads_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "config.yml"
    path.write_text(
        "load:\n  type: concurrent\n  stages:\n"
        "    - num_requests: 5000\n      concurrency_level: 32\n      stop_condition: 't >= 60'\n"
    )
    stage = read_config(str(path)).load.stages[0]
    assert isinstance(stage, ConcurrentLoadStage)
    assert (stage.num_requests, stage.effective_duration) == (5000, 60.0)


# --- TraceSessionReplayLoadStage ----------------------------------------


def test_trace_session_replay_stage_valid() -> None:
    stage = TraceSessionReplayLoadStage(concurrent_sessions=4, session_rate=2, num_sessions=10)
    assert stage.concurrent_sessions == 4
    assert stage.session_rate == 2


def test_trace_session_replay_stage_zero_concurrency_allowed() -> None:
    # 0 = stress-test mode (all sessions at once); explicitly permitted.
    stage = TraceSessionReplayLoadStage(concurrent_sessions=0)
    assert stage.concurrent_sessions == 0


def test_trace_session_replay_stage_rate_cannot_exceed_concurrency() -> None:
    with pytest.raises(ValueError, match="cannot exceed"):
        TraceSessionReplayLoadStage(concurrent_sessions=2, session_rate=5)


def test_trace_session_replay_stage_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        TraceSessionReplayLoadStage(concurrent_sessions=2, bogus_field=1)  # type: ignore[call-arg]


def test_trace_session_replay_stage_max_stage_duration_valid() -> None:
    stage = TraceSessionReplayLoadStage(concurrent_sessions=2, max_stage_duration=30.0)
    assert stage.max_stage_duration == 30.0


def test_trace_session_replay_stage_max_stage_duration_defaults_to_none() -> None:
    stage = TraceSessionReplayLoadStage(concurrent_sessions=2)
    assert stage.max_stage_duration is None


def test_trace_session_replay_stage_max_stage_duration_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        TraceSessionReplayLoadStage(concurrent_sessions=2, max_stage_duration=0)


def test_trace_session_replay_stage_duration_defaults_to_none() -> None:
    assert TraceSessionReplayLoadStage(concurrent_sessions=2).duration is None


def test_trace_session_replay_stage_duration_alone_is_valid() -> None:
    # max_stage_duration is optional: duration on its own bounds load generation, and the
    # teardown grace bounds the wind-down that follows.
    stage = TraceSessionReplayLoadStage(concurrent_sessions=4, duration=1800)
    assert stage.duration == 1800
    assert stage.max_stage_duration is None


def test_trace_session_replay_stage_duration_shorter_than_max_stage_duration_is_valid() -> None:
    stage = TraceSessionReplayLoadStage(concurrent_sessions=4, duration=1800, max_stage_duration=2100)
    assert stage.duration == 1800
    assert stage.max_stage_duration == 2100


def test_trace_session_replay_stage_duration_cannot_exceed_max_stage_duration() -> None:
    # max_stage_duration would fire before the planned stop, reporting FAILED for a run that
    # asked to end.
    with pytest.raises(ValueError, match="must be shorter than max_stage_duration"):
        TraceSessionReplayLoadStage(concurrent_sessions=4, duration=2100, max_stage_duration=1800)


def test_trace_session_replay_stage_duration_cannot_equal_max_stage_duration() -> None:
    # Equal is not shorter: the two deadlines coincide and the failure path wins.
    with pytest.raises(ValueError, match="must be shorter than max_stage_duration"):
        TraceSessionReplayLoadStage(concurrent_sessions=4, duration=1800, max_stage_duration=1800)


def test_trace_session_replay_stage_duration_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        TraceSessionReplayLoadStage(concurrent_sessions=4, duration=0)


def test_trace_session_replay_stage_duration_and_num_sessions_are_exclusive() -> None:
    """Two stop conditions race, and a count-based win misreports the time window.

    The message has to say that, and not that duration "draws sessions for as long as it
    takes": only a cycling generator can do that, so the reason has to hold for every
    generator. Asserted on the wording because the wording is the whole point of the
    error -- it is what tells a user which field to remove and why.
    """
    with pytest.raises(ValueError, match="whichever stop condition is reached first ends the stage"):
        TraceSessionReplayLoadStage(concurrent_sessions=4, duration=1800, num_sessions=100)


def test_trace_session_replay_stage_duration_checked_against_deprecated_timeout() -> None:
    """The cap is still honoured under its old name, so the gap check cannot be bypassed.

    #786 renamed the field and kept `timeout` working, so a config written before that
    rename must still be rejected for leaving no gap -- otherwise the safety net fires
    first and every duration-bounded run reports FAILED. `timeout` folds into
    `max_stage_duration` before field validation, so the error names the live field.
    """
    with pytest.raises(ValueError, match="must be shorter than max_stage_duration"):
        TraceSessionReplayLoadStage.model_validate({"concurrent_sessions": 4, "duration": 2100, "timeout": 1800})


# Inputs: session replay stages with concurrent_sessions=4 (and optional max_stage_duration/duration), no timeout.
# Expected: constructing them emits neither a DeprecationWarning nor a deprecation log warning.
def test_trace_session_replay_stage_without_timeout_does_not_warn(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="inference_perf.config.loadgen.config"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            TraceSessionReplayLoadStage(concurrent_sessions=4)
            TraceSessionReplayLoadStage(concurrent_sessions=4, duration=1800, max_stage_duration=2100)

    deprecation_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert deprecation_warnings == []
    assert caplog.records == []


# Input: a legacy dict with {"timeout": 30.0}, the deprecated spelling of the cap.
# Expected: validation logs the deprecation exactly once, folds the value into
# max_stage_duration, and the model no longer carries a timeout field to read or warn on.
def test_trace_session_replay_stage_with_timeout_warns(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="inference_perf.config.loadgen.config"):
        stage = TraceSessionReplayLoadStage.model_validate({"concurrent_sessions": 4, "timeout": 30.0})

    deprecations = [r for r in caplog.records if "load.stages[].timeout is deprecated" in r.message]
    assert len(deprecations) == 1
    assert stage.max_stage_duration == 30.0
    assert "timeout" not in type(stage).model_fields


# Input: a legacy dict setting both spellings of the cap, timeout=30.0 and max_stage_duration=45.0.
# Expected: validation rejects the pair instead of silently preferring one; before #1124 the
# new field won and timeout was ignored.
def test_trace_session_replay_stage_rejects_both_cap_spellings() -> None:
    with pytest.raises(ValueError, match="two spellings of the same wall-clock cap"):
        TraceSessionReplayLoadStage.model_validate({"concurrent_sessions": 4, "max_stage_duration": 45.0, "timeout": 30.0})


# Input: a legacy dict with an explicit {"timeout": None}, as a dumped config can hold.
# Expected: the key is dropped before extra="forbid" sees it, no deprecation is logged, and
# no cap is set.
def test_trace_session_replay_stage_ignores_a_null_timeout(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="inference_perf.config.loadgen.config"):
        stage = TraceSessionReplayLoadStage.model_validate({"concurrent_sessions": 4, "timeout": None})

    assert caplog.records == []
    assert stage.max_stage_duration is None


# stop_condition '(t >= 1800) | (errors >= 10)' on a session stage: its deadline is 1800.0, it reads the
# measured signal errors, and it holds once by default.
def test_trace_session_replay_stage_stop_condition_valid() -> None:
    stage = TraceSessionReplayLoadStage(concurrent_sessions=16, stop_condition="(t >= 1800) | (errors >= 10)")
    assert stage.effective_duration == 1800.0
    assert stage.predicate is not None and stage.predicate.measured_symbols == {"errors"}
    assert stage.stop_settings == StopConditionConfig(condition="(t >= 1800) | (errors >= 10)")


# duration=30 is shorthand for stop_condition 't >= 30.0': same predicate source, deadline 30.0, nothing measured.
def test_trace_session_replay_stage_duration_is_stop_condition_shorthand() -> None:
    stage = TraceSessionReplayLoadStage(concurrent_sessions=4, duration=30)
    assert stage.stop_settings == StopConditionConfig(condition="t >= 30.0")
    assert stage.effective_duration == 30.0
    assert stage.predicate is not None and not stage.predicate.measured_symbols


# A stage bounded by num_sessions=10, or by nothing (all remaining sessions), has no stop condition and no deadline.
def test_trace_session_replay_stage_count_bounded_has_no_stop_condition() -> None:
    for stage in (
        TraceSessionReplayLoadStage(concurrent_sessions=4, num_sessions=10),
        TraceSessionReplayLoadStage(concurrent_sessions=4),
    ):
        assert stage.stop_settings is None
        assert stage.predicate is None
        assert stage.effective_duration is None


# The object form {condition: '(t >= 600) | (errors >= 3)', hold: 2} keeps its hold of 2.
def test_trace_session_replay_stage_stop_condition_object_form() -> None:
    settings = StopConditionConfig(condition="(t >= 600) | (errors >= 3)", hold=2)
    stage = TraceSessionReplayLoadStage(concurrent_sessions=4, stop_condition=settings)
    assert stage.stop_settings == settings
    assert stage.effective_duration == 600.0


# stop_condition 't >= 60' with duration=60, or with num_sessions=100, is rejected: each one ends the stage.
def test_trace_session_replay_stage_stop_condition_excludes_duration_and_num_sessions() -> None:
    with pytest.raises(ValueError, match="stop_condition and duration cannot both be set"):
        TraceSessionReplayLoadStage(concurrent_sessions=4, stop_condition="t >= 60", duration=60)
    with pytest.raises(ValueError, match="stop_condition and num_sessions cannot both be set"):
        TraceSessionReplayLoadStage(concurrent_sessions=4, stop_condition="t >= 60", num_sessions=100)


# A condition that never holds on time alone, 'quantile_over_time(0.99, ttft[30s]) > 2', fails at load with the
# same reason a constant stage gets.
def test_trace_session_replay_stage_rejects_condition_without_deadline() -> None:
    with pytest.raises(ValueError, match="it must also hold on time alone"):
        TraceSessionReplayLoadStage(concurrent_sessions=4, stop_condition="quantile_over_time(0.99, ttft[30s]) > 2")


# '(t >= 600) | (avg_over_sent(ttft, 0, 10) > 2)' is rejected on a session stage: events are sent as their
# dependencies finish, so the stage has no send order for _over_sent to count.
def test_trace_session_replay_stage_rejects_over_sent_terms() -> None:
    with pytest.raises(ValueError, match="counts requests in the order they were sent"):
        TraceSessionReplayLoadStage(concurrent_sessions=4, stop_condition="(t >= 600) | (avg_over_sent(ttft, 0, 10) > 2)")


# _over_time and _over_last window terms (whose sent_stop is None) are accepted on a session stage,
# populate predicate.terms, and pickle cleanly.
def test_trace_session_replay_stage_accepts_window_terms() -> None:
    import pickle

    stage = TraceSessionReplayLoadStage(
        concurrent_sessions=4,
        stop_condition="(t >= 600) | (quantile_over_time(0.99, ttft[30s]) > 2) | (avg_over_last(error, 10) >= 1)",
    )
    assert stage.predicate is not None and len(stage.predicate.terms) == 2
    restored = pickle.loads(pickle.dumps(stage))
    assert isinstance(restored, TraceSessionReplayLoadStage)
    assert restored.effective_duration == 600.0


# A deadline of 1800s against max_stage_duration=1800 (or timeout=1200) is rejected, since the safety limit would
# fail every run before the condition could end it. 1799s against 1800 is accepted.
def test_trace_session_replay_stage_stop_condition_deadline_shorter_than_cap() -> None:
    with pytest.raises(ValueError, match="holds by 1800s, which must be shorter than max_stage_duration"):
        TraceSessionReplayLoadStage(
            concurrent_sessions=4, stop_condition="(t >= 1800) | (errors >= 10)", max_stage_duration=1800
        )
    with pytest.raises(ValueError, match="must be shorter than max_stage_duration"):
        TraceSessionReplayLoadStage.model_validate({"concurrent_sessions": 4, "stop_condition": "t >= 1800", "timeout": 1200})
    TraceSessionReplayLoadStage(concurrent_sessions=4, stop_condition="t >= 1799", max_stage_duration=1800)


# A session stage's bad stop_condition is reported under the field's name: "stop_condition 't < 60' holds only on [0, 60);".
def test_trace_session_replay_stage_stop_condition_error_names_the_field() -> None:
    with pytest.raises(ValueError, match=r"stop_condition 't < 60' holds only on \[0, 60\);"):
        TraceSessionReplayLoadStage(concurrent_sessions=4, stop_condition="t < 60")


# A 30-clause condition, 495 characters, with deadline 1800 against max_stage_duration=1800: the cap error quotes its
# first 80 characters and its length, not the whole condition.
def test_trace_session_replay_stage_cap_error_quotes_a_long_condition_up_to_80_characters() -> None:
    condition = " | ".join(["(t >= 1800)"] + [f"(errors >= {n})" for n in range(1, 30)])
    assert len(condition) == 495
    with pytest.raises(ValueError) as rejected:
        TraceSessionReplayLoadStage(concurrent_sessions=4, stop_condition=condition, max_stage_duration=1800)
    message = str(rejected.value)
    assert f"stop_condition {condition[:80]!r}... (495 characters) holds by 1800s, which must be shorter" in message
    assert "(errors >= 29)" not in message


# --- LoadConfig cross-stage validation -----------------------------------


def test_load_config_defaults_to_constant() -> None:
    assert LoadConfig().type == LoadType.CONSTANT


def test_sweep_with_concurrent_is_error() -> None:
    with pytest.raises(ValueError, match="Cannot have sweep config with CONCURRENT"):
        LoadConfig(
            type=LoadType.CONCURRENT,
            sweep=SweepConfig(type=StageGenType.GEOM),
            stages=[ConcurrentLoadStage(num_requests=10, concurrency_level=1)],
        )


def test_sweep_with_trace_session_replay_is_error() -> None:
    with pytest.raises(ValueError, match="Cannot have sweep config with TRACE_SESSION_REPLAY"):
        LoadConfig(
            type=LoadType.TRACE_SESSION_REPLAY,
            sweep=SweepConfig(type=StageGenType.GEOM),
            stages=[TraceSessionReplayLoadStage(concurrent_sessions=1)],
        )


def test_concurrent_load_type_requires_concurrent_stage() -> None:
    with pytest.raises(ValueError, match="CONCURRENT load type requires ConcurrentLoadStage"):
        LoadConfig(
            type=LoadType.CONCURRENT,
            stages=[StandardLoadStage(rate=10, duration=60)],
        )


def test_constant_load_type_requires_standard_stage() -> None:
    with pytest.raises(ValueError, match="CONSTANT load type requires StandardLoadStage"):
        LoadConfig(
            type=LoadType.CONSTANT,
            stages=[ConcurrentLoadStage(num_requests=10, concurrency_level=1)],
        )


def test_trace_session_replay_load_type_requires_session_stage() -> None:
    with pytest.raises(ValueError, match="TRACE_SESSION_REPLAY load type requires TraceSessionReplayLoadStage"):
        LoadConfig(
            type=LoadType.TRACE_SESSION_REPLAY,
            stages=[StandardLoadStage(rate=10, duration=60)],
        )


def test_multilora_traffic_split_must_sum_to_one() -> None:
    with pytest.raises(ValueError, match=r"MultiLoRA traffic split.*does not add up to 1.0"):
        LoadConfig(
            lora_traffic_split=[
                MultiLoRAConfig(name="a", split=0.5),
                MultiLoRAConfig(name="b", split=0.4),
            ]
        )


def test_multilora_traffic_split_summing_to_one_is_ok() -> None:
    cfg = LoadConfig(
        lora_traffic_split=[
            MultiLoRAConfig(name="a", split=0.5),
            MultiLoRAConfig(name="b", split=0.5),
        ]
    )
    assert cfg.lora_traffic_split is not None
    assert len(cfg.lora_traffic_split) == 2


# --- BatchLoadStage and the batch load type --------------------------------


# Input: load type batch with one stage of two jobs, {batch_size: 1, completion_window: 30m} and {batch_size: 3}.
# Expected: the stage is a BatchLoadStage, the second job's window defaults to 24h, and the stage polls every 5 s.
def test_batch_load_type_reads_its_jobs() -> None:
    config = LoadConfig.model_validate(
        {"type": "batch", "stages": [{"batches": [{"batch_size": 1, "completion_window": "30m"}, {"batch_size": 3}]}]}
    )

    (stage,) = config.stages
    assert isinstance(stage, BatchLoadStage)
    assert [(job.batch_size, job.completion_window) for job in stage.batches] == [(1, "30m"), (3, "24h")]
    assert stage.poll_interval_sec == 5.0


# Input: a batch stage with an empty batches list. Expected: ValidationError, since the stage would submit nothing.
def test_batch_stage_needs_at_least_one_job() -> None:
    with pytest.raises(ValidationError):
        BatchLoadStage(batches=[])


# Input: a job with batch_size 0. Expected: ValidationError, since a batch needs at least one line.
def test_batch_job_size_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        BatchJobConfig(batch_size=0)


# Input: a batch stage with poll_interval_sec 0. Expected: ValidationError, since 0 would poll the server in a busy loop.
def test_batch_stage_poll_interval_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        BatchLoadStage(batches=[BatchJobConfig(batch_size=1)], poll_interval_sec=0)


# Input: load type batch with a constant-rate stage. Expected: ValueError naming the stage type batch needs.
def test_batch_load_type_requires_batch_stage() -> None:
    with pytest.raises(ValueError, match="BATCH load type requires BatchLoadStage"):
        LoadConfig(type=LoadType.BATCH, stages=[StandardLoadStage(rate=10, duration=60)])


# Input: load type batch with a geometric sweep. Expected: ValueError, since a sweep probes a request rate,
# which a batch run does not have.
def test_sweep_with_batch_is_error() -> None:
    with pytest.raises(ValueError, match="Cannot have sweep config with BATCH"):
        LoadConfig(
            type=LoadType.BATCH,
            sweep=SweepConfig(type=StageGenType.GEOM),
            stages=[BatchLoadStage(batches=[BatchJobConfig(batch_size=1)])],
        )


# --- StandardLoadStage.stop_condition ------------------------------------------


# rate=10 with stop_condition 't >= 60' and no duration is valid; effective_duration is 60.0 and the parsed predicate is exposed.
def test_standard_load_stage_stop_condition_valid() -> None:
    stage = StandardLoadStage(rate=10, stop_condition="t >= 60")
    assert stage.duration is None
    assert stage.effective_duration == 60.0
    assert stage.predicate is not None
    assert stage.predicate.boundary == 60.0


# duration=60 is shorthand for stop_condition 't >= 60': the stage's predicate is Predicate('t >= 60') with
# boundary 60.0, while the user-facing fields keep what was written (duration 60, stop_condition None).
def test_standard_load_stage_duration_is_stop_condition_shorthand() -> None:
    stage = StandardLoadStage(rate=10, duration=60)
    assert stage.predicate.raw == "t >= 60"
    assert stage.effective_duration == 60.0
    assert stage.duration == 60
    assert stage.stop_condition is None


# For every integer duration 1..600 the shorthand's boundary is exactly float(duration), so a duration
# stage's window is unchanged by routing it through Predicate.
def test_duration_shorthand_boundary_is_exact() -> None:
    for d in range(1, 601):
        assert StandardLoadStage(rate=1, duration=d).effective_duration == float(d)


# Assigning duration=90 after construction (as main.py does for concurrent stages) moves the window to 90.0:
# the predicate is rebuilt from the current fields, not frozen at validation time.
def test_duration_assignment_after_construction_rebuilds_predicate() -> None:
    stage = StandardLoadStage(rate=10, duration=60)
    stage.duration = 90
    assert stage.predicate.raw == "t >= 90"
    assert stage.effective_duration == 90.0


# stop_rules is cached on the stage and keyed by duration and the entries. Input: duration 60 with one entry
# 'errors >= 5' named error_limit, read once, then read again unchanged. Expected: the same cached list both times.
def test_stop_rules_reread_without_change_reuses_the_cache() -> None:
    stage = StandardLoadStage(
        rate=10, duration=60, stop_conditions=[NamedStopCondition(name="error_limit", condition="errors >= 5")]
    )
    assert stage.stop_rules is stage.stop_rules


# The same stage with duration assigned 90 after stop_rules was read (pydantic does not re-run validators on
# assignment). Expected: the rules are rebuilt, so the entry's deadline moves from 60 to 90.
def test_stop_rules_duration_assignment_rebuilds_the_rules() -> None:
    stage = StandardLoadStage(
        rate=10, duration=60, stop_conditions=[NamedStopCondition(name="error_limit", condition="errors >= 5")]
    )
    first = stage.stop_rules
    assert first[0].predicate.boundary == 60.0
    stage.duration = 90
    rules = stage.stop_rules
    assert rules is not first
    assert rules[0].predicate.boundary == 90.0


# The same stage with stop_conditions replaced by one entry 'errors >= 1' named any_error after stop_rules was
# read. Expected: the rules are rebuilt and name the new entry.
def test_stop_rules_stop_conditions_assignment_rebuilds_the_rules() -> None:
    stage = StandardLoadStage(
        rate=10, duration=60, stop_conditions=[NamedStopCondition(name="error_limit", condition="errors >= 5")]
    )
    assert [rule.name for rule in stage.stop_rules] == ["error_limit"]
    stage.stop_conditions = [NamedStopCondition(name="any_error", condition="errors >= 1")]
    assert [rule.name for rule in stage.stop_rules] == ["any_error"]


# The same stage with its entry's hold changed in place from 1 to 3 after stop_rules was read. Expected: the
# rules are rebuilt with hold 3, since the cache key holds each entry's hold, not the list object.
def test_stop_rules_hold_change_in_place_rebuilds_the_rules() -> None:
    stage = StandardLoadStage(
        rate=10, duration=60, stop_conditions=[NamedStopCondition(name="error_limit", condition="errors >= 5")]
    )
    assert [rule.hold for rule in stage.stop_rules] == [1]
    assert stage.stop_conditions is not None
    stage.stop_conditions[0].hold = 3
    assert [rule.hold for rule in stage.stop_rules] == [3]


# 't >= 60.5' is allowed even though duration must be an int; effective_duration is 60.5.
def test_standard_load_stage_stop_condition_fractional_boundary() -> None:
    assert StandardLoadStage(rate=10, stop_condition="t >= 60.5").effective_duration == 60.5


# rate=10 with neither duration nor stop_condition is rejected naming both fields.
def test_standard_load_stage_requires_duration_or_stop_condition() -> None:
    with pytest.raises(ValidationError, match="Exactly one of duration or stop_condition"):
        StandardLoadStage(rate=10)


# rate=10 with duration=60 AND stop_condition 't >= 60' is rejected: the two bound the same window.
def test_standard_load_stage_rejects_duration_and_stop_condition_together() -> None:
    with pytest.raises(ValidationError, match="Exactly one of duration or stop_condition"):
        StandardLoadStage(rate=10, duration=60, stop_condition="t >= 60")


# 'Eq(t, 60)' holds only at one instant; the stage is rejected with the predicate's own message.
def test_standard_load_stage_stop_condition_single_instant_rejected() -> None:
    with pytest.raises(ValidationError, match="uses equality"):
        StandardLoadStage(rate=10, stop_condition="Eq(t, 60)")


# 't < 60' already holds at t=0; the stage is rejected with the predicate's own message.
def test_standard_load_stage_stop_condition_lapsing_rejected() -> None:
    with pytest.raises(ValidationError, match=r"holds only on \[0, 60\);"):
        StandardLoadStage(rate=10, stop_condition="t < 60")


# A CONSTANT LoadConfig accepts a stop_condition stage alongside a duration stage; both are StandardLoadStage.
def test_load_config_accepts_stop_condition_stage() -> None:
    cfg = LoadConfig(
        type=LoadType.CONSTANT,
        stages=[StandardLoadStage(rate=10, duration=60), StandardLoadStage(rate=10, stop_condition="t >= 60")],
    )
    assert [s.effective_duration for s in cfg.stages if isinstance(s, StandardLoadStage)] == [60.0, 60.0]


# TRACE_REPLAY takes its request count and timing from the trace, so a stage's stop_condition would be accepted
# and then ignored. Input: a TRACE_REPLAY LoadConfig with stop_condition 't >= 60'. Expected: rejected at load,
# naming the stage. A plain duration stays accepted, since the shipped trace_replay example sets one.
def test_trace_replay_rejects_stop_condition() -> None:
    with pytest.raises(ValidationError, match="Stage 0: stop_condition has no effect under TRACE_REPLAY"):
        LoadConfig(type=LoadType.TRACE_REPLAY, stages=[StandardLoadStage(rate=1, stop_condition="t >= 60")])
    LoadConfig(type=LoadType.TRACE_REPLAY, stages=[StandardLoadStage(rate=1, duration=30)])


# stop_conditions is rejected under TRACE_REPLAY the same way, naming the field.
def test_trace_replay_rejects_stop_conditions() -> None:
    stage = StandardLoadStage(rate=1, duration=30, stop_conditions=[NamedStopCondition(name="cap", condition="t >= 60")])
    with pytest.raises(ValidationError, match="Stage 0: stop_conditions has no effect under TRACE_REPLAY"):
        LoadConfig(type=LoadType.TRACE_REPLAY, stages=[stage])


# Same reasoning for rate: under TRACE_REPLAY a rate expression would be accepted and ignored. Input: a
# TRACE_REPLAY LoadConfig with rate '5 + t/2'. Expected: rejected at load, naming the stage. A numeric rate
# stays accepted, since the shipped trace_replay example sets one as a placeholder.
def test_trace_replay_rejects_rate_expression() -> None:
    with pytest.raises(ValidationError, match="Stage 0: a rate expression has no effect under TRACE_REPLAY"):
        LoadConfig(type=LoadType.TRACE_REPLAY, stages=[StandardLoadStage(rate="5 + t/2", duration=30)])
    LoadConfig(type=LoadType.TRACE_REPLAY, stages=[StandardLoadStage(rate=1, duration=30)])


# --- StandardLoadStage.stop_condition over measured terms ------------------------


# The object form {condition: '(t >= 300) | (avg_over_last(error, 20) > 0.5)', hold: 3} loads with that hold;
# the stage's effective_duration is the 300s deadline and its predicate reads one term.
def test_standard_load_stage_stop_condition_object_form() -> None:
    stage = StandardLoadStage(
        rate=10, stop_condition={"condition": "(t >= 300) | (avg_over_last(error, 20) > 0.5)", "hold": 3}
    )
    assert isinstance(stage.stop_condition, StopConditionConfig)
    assert stage.stop_settings == StopConditionConfig(condition="(t >= 300) | (avg_over_last(error, 20) > 0.5)", hold=3)
    assert stage.effective_duration == 300.0
    assert [term.source for term in stage.predicate.terms.values()] == ["avg_over_last(error, 20)"]


# A string stop_condition and the duration shorthand both normalise to the object form with hold 1.
def test_stop_settings_defaults() -> None:
    by_string = StandardLoadStage(rate=10, stop_condition="(t >= 300) | (errors >= 10)")
    assert by_string.stop_settings == StopConditionConfig(condition="(t >= 300) | (errors >= 10)", hold=1)
    assert StandardLoadStage(rate=10, duration=60).stop_settings == StopConditionConfig(condition="t >= 60")


# hold=0 is rejected, as is a 'window' key: the window lives in the condition now.
def test_stop_condition_object_form_bounds() -> None:
    with pytest.raises(ValidationError):
        StopConditionConfig(condition="t >= 60", hold=0)
    with pytest.raises(ValidationError):
        StandardLoadStage(rate=10, stop_condition={"condition": "t >= 60", "window": 5})


# 'errors >= 10' alone cannot end the stage on time; rejected at config load with the form to use.
def test_stop_condition_measured_only_rejected() -> None:
    with pytest.raises(ValidationError, match="must also hold on time alone"):
        StandardLoadStage(rate=10, stop_condition="errors >= 10")


# At rate 2 a 60s stage sends 120 requests: 'avg_over_sent(ttft, 100, 120)' loads, 'avg_over_sent(ttft, 100, 121)'
# is rejected because request 121 is never sent.
def test_over_sent_must_fit_in_the_stage() -> None:
    StandardLoadStage(rate=2, stop_condition="(t >= 60) | (avg_over_sent(ttft, 100, 120) > 1)")
    with pytest.raises(ValidationError, match="reads requests up to 121, but the stage sends 120 by its 60s deadline"):
        StandardLoadStage(rate=2, stop_condition="(t >= 60) | (avg_over_sent(ttft, 100, 121) > 1)")


# Reassigning the object form rebuilds the predicate: 't >= 60' replaced by '(t >= 120) | (errors >= 1)' gives
# effective_duration 120.0 and a predicate that reads errors.
def test_predicate_rebuilt_when_object_form_changes() -> None:
    stage = StandardLoadStage(rate=10, stop_condition=StopConditionConfig(condition="t >= 60"))
    assert stage.effective_duration == 60.0
    stage.stop_condition = StopConditionConfig(condition="(t >= 120) | (errors >= 1)")
    assert stage.effective_duration == 120.0
    assert stage.predicate.signals == {"errors"}


# TRACE_REPLAY rejects the object form of stop_condition the way it rejects the string.
def test_trace_replay_rejects_object_form() -> None:
    with pytest.raises(ValidationError, match="Stage 0: stop_condition has no effect under TRACE_REPLAY"):
        LoadConfig(
            type=LoadType.TRACE_REPLAY,
            stages=[StandardLoadStage(rate=1, stop_condition={"condition": "(t >= 60) | (errors >= 1)"})],
        )


# A stage's bad stop_condition is reported under the field's name: "stop_condition 't < 60' holds only on [0, 60);".
def test_standard_load_stage_stop_condition_error_names_the_field() -> None:
    with pytest.raises(ValidationError, match=r"stop_condition 't < 60' holds only on \[0, 60\);"):
        StandardLoadStage(rate=10, stop_condition="t < 60")


# The _over_sent bound counts the requests a rate expression sends: '2*t' over a 10s stage integrates to 100, so
# 'avg_over_sent(ttft, 90, 100)' loads and 'avg_over_sent(ttft, 90, 101)' is rejected.
def test_over_sent_bound_follows_a_rate_expression() -> None:
    StandardLoadStage(rate="2*t", stop_condition="(t >= 10) | (avg_over_sent(ttft, 90, 100) > 1)")
    with pytest.raises(ValidationError, match="reads requests up to 101, but the stage sends 100 by its 10s deadline"):
        StandardLoadStage(rate="2*t", stop_condition="(t >= 10) | (avg_over_sent(ttft, 90, 101) > 1)")


# warmup is a field of every stage type and off by default: a standard, a concurrent and a session run load with it on
# their first two stages of three.
def test_warmup_on_the_first_stages_of_each_type() -> None:
    session = {"concurrent_sessions": 2, "num_sessions": 5}
    for load_type, stage in (
        ("constant", {"rate": 1, "duration": 5}),
        ("concurrent", {"num_requests": 20, "concurrency_level": 4}),
        ("trace_session_replay", session),
    ):
        config = LoadConfig.model_validate({"type": load_type, "stages": [{**stage, "warmup": True}] * 2 + [stage]})
        assert [s.warmup for s in config.stages] == [True, True, False]


# Rejected, naming the stage: warmup with load.sweep, which replaces load.stages; on a batch stage, which reports jobs;
# on every stage, which would leave no request to report; and on a stage between two measured ones or after the last one.
@pytest.mark.parametrize(
    "load, message",
    [
        (
            {"stages": [{"rate": 1, "duration": 5}, {"rate": 1, "duration": 5, "warmup": True}], "sweep": {"type": "linear"}},
            "Stage 1: warmup cannot be used with load.sweep",
        ),
        (
            {"type": "batch", "stages": [{"batches": [{"batch_size": 2}], "warmup": True}, {"batches": [{"batch_size": 2}]}]},
            "Stage 0: warmup is not supported on BATCH stages",
        ),
        ({"stages": [{"rate": 1, "duration": 5, "warmup": True}] * 2}, "Every stage in load.stages is a warmup stage"),
        (
            {"stages": [{"rate": 1, "duration": 5, "warmup": warmup} for warmup in (True, False, True, False)]},
            "Stage 2: a warmup stage must come before every measured stage",
        ),
        (
            {"stages": [{"rate": 1, "duration": 5}, {"rate": 1, "duration": 5, "warmup": True}]},
            "Stage 1: a warmup stage must come before every measured stage",
        ),
    ],
)
def test_warmup_is_rejected_where_the_reports_cannot_leave_it_out(load: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        LoadConfig.model_validate(load)
