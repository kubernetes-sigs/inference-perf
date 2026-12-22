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
import math
import time
from dataclasses import dataclass
from tokenize import TokenError
from enum import Enum
from typing import Annotated, List, Optional, Sequence, Union

import numpy as np
from inference_perf.config.common import StrictBaseModel
from pydantic import ConfigDict, Field, PrivateAttr, field_validator, model_validator

from inference_perf.config.datagen.replay import TraceConfig
from inference_perf.utils.cpu_count import default_cpu_count
from inference_perf.utils.numeric.concurrency_schedule import ConcurrencySchedule
from inference_perf.utils.numeric.expression import Expression, Predicate
from inference_perf.utils.numeric.rate_schedule import RateSchedule, random_rate_error
from inference_perf.utils.numeric.request_schedule import (
    RequestSchedule,
    expected_random_request_count,
    max_possible_random_requests,
    validate_random_request_interval,
)

logger = logging.getLogger(__name__)


class LoadType(Enum):
    CONSTANT = "constant"
    POISSON = "poisson"
    TRACE_REPLAY = "trace_replay"
    CONCURRENT = "concurrent"
    TRACE_SESSION_REPLAY = "trace_session_replay"
    BATCH = "batch"


class LoadStage(StrictBaseModel):
    """Base class for load stages. Use specific subclasses for different load types."""

    pass


class StopConditionConfig(StrictBaseModel):
    """The object form of ``stop_condition``: the condition plus how long it must hold."""

    condition: str = Field(..., description="The stop condition; see stop_condition for what it may contain.")
    hold: int = Field(
        default=1,
        ge=1,
        description=(
            "Consecutive evaluations on which the condition must hold before it ends the stage. It is evaluated "
            "on every finished request, and once a second while none finish."
        ),
    )


class NamedStopCondition(StopConditionConfig):
    """One entry of ``stop_conditions``: a stop condition with a name that says which rule ended the stage."""

    name: str = Field(
        ...,
        min_length=1,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$",
        description=(
            "Name recorded as the stop reason when this condition ends the stage, e.g. 'ttft_slo_breach'. "
            "A letter or digit, then letters, digits, '_', '.' or '-'."
        ),
    )


@dataclass(frozen=True)
class StopRule:
    """One compiled stop condition of a stage: its name, its predicate and its hold."""

    name: str
    predicate: Predicate
    hold: int


# The stop reasons inference_perf_stage_stops_total reports for a stage that no stop_conditions entry
# ended, so no entry may use one as its name: "duration" for a stage that ran to its deadline,
# "stop_condition" for a stage's single stop_condition, and the lowercase StageStatus name of a stage
# that ended abnormally.
DURATION_STOP_REASON = "duration"
SINGLE_STOP_REASON = "stop_condition"
ABNORMAL_STOP_REASONS = ("failed", "timed_out", "interrupted")
RESERVED_STOP_REASONS = (DURATION_STOP_REASON, SINGLE_STOP_REASON, *ABNORMAL_STOP_REASONS)


def _compile_stop_conditions(conditions: Sequence[NamedStopCondition], duration: Optional[int]) -> List[StopRule]:
    """Compile ``stop_conditions`` against one shared deadline.

    The deadline is ``duration`` or the earliest time a rule holds on time
    alone, whichever comes first. Each rule is compiled as ``(condition) |
    (t >= deadline)``, so a rule over measured terms alone, e.g. ``errors >=
    10``, is a valid entry. It can only end the stage before the deadline,
    which is when the stage ends anyway.
    """
    names = [condition.name for condition in conditions]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"stop_conditions names must be unique within a stage; repeated: {duplicates}.")
    reserved = [name for name in RESERVED_STOP_REASONS if name in names]
    if reserved:
        raise ValueError(
            f"stop_conditions cannot use the name {reserved[0]!r}: it is a stop reason the run reports for a stage "
            f"no entry ended. Reserved names: {', '.join(RESERVED_STOP_REASONS)}."
        )
    deadlines = [float(duration)] if duration is not None else []
    errors: List[str] = []
    for condition in conditions:
        try:
            deadlines.append(Predicate(condition.condition, name=f"stop_conditions[{condition.name}]").boundary)
        except ValueError as e:
            # Only a missing time bound is filled in by the shared deadline. Any other error is the entry as the
            # user wrote it: swallowing it lets `(condition) | (t >= deadline)` repair unbalanced parentheses, and
            # hides a later entry's syntax error behind the first entry's missing-deadline message.
            message = str(e)
            if "never holds on time alone" not in message and "can only hold on measured values" not in message:
                raise
            errors.append(message)
        except (SyntaxError, TokenError) as e:
            # The tokenizer raises these rather than ValueError. Reported against the user's text, not the
            # deadline wrap, which can turn a spare ')' into a condition that parses.
            raise ValueError(f"Could not parse stop_conditions[{condition.name}] {condition.condition!r}: {e}") from e
    if not deadlines:
        raise ValueError(
            "stop_conditions needs a deadline: set duration as the stage's ceiling, or give one entry a time "
            f"bound such as 't >= 600'. None of the entries holds on time alone ({errors[0]})"
        )
    deadline = min(deadlines)
    return [
        StopRule(
            name=condition.name,
            predicate=Predicate(f"({condition.condition}) | (t >= {deadline!r})", name=f"stop_conditions[{condition.name}]"),
            hold=condition.hold,
        )
        for condition in conditions
    ]


class StandardLoadStage(LoadStage):
    """Load stage for CONSTANT and POISSON load types.

    A stage's dispatch window is bounded by exactly one of ``duration`` (seconds)
    or ``stop_condition`` (a condition over stage time ``t`` and measured terms,
    e.g. ``"t >= 60"`` or ``"(t >= 600) | (quantile_over_time(0.99, ttft[30s]) > 2)"``).
    ``duration: N`` is shorthand for ``stop_condition: "t >= N"``: both compile
    to the same :class:`Predicate`. The load generator schedules against the
    predicate's deadline and, when the condition reads measured terms, ends the
    stage early on what it observes.

    ``stop_conditions`` is a list of named conditions, each with its own
    ``hold``, in place of ``stop_condition``. ``duration`` is then optional and
    acts as the stage's ceiling. Whichever entry holds first ends the stage, and
    its name is recorded as the reason.

    How requests are spaced inside the window is set by exactly one of ``rate``
    (requests per second, spaced by ``load.type``) or ``request_interval`` (the gap
    between consecutive requests, which may be a random variable and is the
    arrival process itself; works with ``load.type: constant`` or omitted, and is
    rejected under ``poisson`` and ``trace_replay``).
    """

    rate: Optional[Union[Annotated[float, Field(ge=0, allow_inf_nan=False)], str]] = Field(
        default=None,
        description=(
            "Request rate (QPS): a nonnegative number, or an expression over stage time t (seconds) such as "
            "'10 + 5*sin(2*pi*t/60)' or 'Min(5 + t/2, 40)'. An expression is never random, need not mention t, "
            "and must be nonnegative over the stage. A rate that is zero for the whole stage sends zero requests. "
            "Exactly one of rate or request_interval is required."
        ),
    )
    request_interval: Optional[Union[Annotated[float, Field(gt=0)], str]] = Field(
        default=None,
        description=(
            "Seconds between consecutive requests: a positive number for even spacing, or an expression that "
            "may draw from a distribution, such as 'Exponential(10)' (a Poisson process at 10 QPS), "
            "'Uniform(0.05, 0.15)' or 'Gamma(0.5, 0.2)', and may vary with stage time t. A gap that is not random "
            "is the rate 1/request_interval. Must be positive. The stage sends however many "
            "requests fit in its window. Exactly one of rate or request_interval is required. Works with "
            "load.type: constant (or omitted); rejected under poisson and trace_replay."
        ),
    )
    duration: Optional[int] = Field(
        default=None,
        gt=0,
        description=(
            "Seconds to sustain the rate. Exactly one of duration or stop_condition is required "
            "(or stop_conditions, with or without duration)."
        ),
    )
    stop_condition: Optional[Union[str, StopConditionConfig]] = Field(
        default=None,
        description=(
            "Condition at which the stage stops admitting requests, over stage time t (seconds) and measured "
            "terms such as 'quantile_over_time(0.99, ttft[30s])' or 'avg_over_last(error, 100)', e.g. 't >= 60' "
            "or '(t >= 600) | (quantile_over_time(0.99, ttft[30s]) > 2)'. Series use short names (ttft, not "
            "time_to_first_token); see docs/expressions.md. It must end the stage on time alone, so a measured "
            "term can only end it earlier. A string holds once, the object form sets hold. Exactly one of "
            "duration or stop_condition is required."
        ),
    )
    stop_conditions: Optional[List[NamedStopCondition]] = Field(
        default=None,
        min_length=1,
        description=(
            "Named stop conditions, each with its own hold, in place of stop_condition, e.g. "
            "[{name: ttft_slo_breach, condition: '(t >= 30) & (quantile_over_time(0.99, ttft[30s]) > 2)', "
            "hold: 3}, {name: error_limit, condition: 'errors >= 10'}]. The first to hold ends the stage and "
            "its name is recorded as the stop reason; on the same evaluation the earlier entry wins. The stage "
            "ends by duration, if set, or by the earliest time an entry holds on time alone, so an entry over "
            "measured terms only needs one of those. Names must be unique and cannot be 'duration', 'stop_condition', "
            "'failed', 'timed_out' or 'interrupted'."
        ),
    )

    # These fields should not be set for standard load types
    num_requests: Optional[int] = Field(default=None, description="Not used for standard load types")
    concurrency_level: Optional[int] = Field(default=None, description="Not used for standard load types")

    _predicate: Optional[Predicate] = PrivateAttr(default=None)
    _stop_rules: Optional[List[StopRule]] = PrivateAttr(default=None)
    _stop_rules_source: Optional[tuple[object, ...]] = PrivateAttr(default=None)
    _rate_schedule: Optional[RateSchedule] = PrivateAttr(default=None)
    _request_schedule: Optional[RequestSchedule] = PrivateAttr(default=None)
    _schedule_seed: Optional[int] = PrivateAttr(default=None)

    def __getstate__(self) -> dict[str, object]:
        # Predicate, the stop rules, RateSchedule, and RequestSchedule hold SymPy AST nodes and
        # lambdify closures that cannot be pickled and would clutter startup
        # yaml.dump logs; the properties rebuild them lazily on demand.
        # _schedule_seed is kept so unpickling a random request_interval stage
        # reproduces the exact same schedule.
        state = dict(super().__getstate__())
        private = state.get("__pydantic_private__")
        if isinstance(private, dict):
            state["__pydantic_private__"] = {
                k: (
                    None
                    if k in ("_predicate", "_stop_rules", "_stop_rules_source", "_rate_schedule", "_request_schedule")
                    else v
                )
                for k, v in private.items()
            }
        return state

    def _set_schedule_seed(self, seed: int) -> None:
        if self._schedule_seed != seed:
            self._schedule_seed = seed
            self._request_schedule = None

    def _build_request_interval_expression(self, duration: float) -> Expression:
        assert self.request_interval is not None
        try:
            expression = Expression(self.request_interval, minimum=0, duration=duration, time_in_parameters=True)
        except TypeError as exc:
            raise ValueError(f"request_interval {self.request_interval!r} is not real.") from exc
        try:
            expression.require_valid_draws()
        except ValueError as e:
            raise ValueError(
                f"request_interval: {e} A load that pauses or starts from zero is written with rate, which may be zero."
            ) from e
        return expression

    @model_validator(mode="after")
    def validate_standard_fields(self) -> "StandardLoadStage":
        if self.num_requests is not None:
            raise ValueError("num_requests should not be set for CONSTANT/POISSON load types")
        if self.concurrency_level is not None:
            raise ValueError("concurrency_level should not be set for CONSTANT/POISSON load types")
        if self.stop_conditions is not None:
            if self.stop_condition is not None:
                raise ValueError(
                    "stop_condition and stop_conditions cannot both be set: put the condition in stop_conditions "
                    "as one more named entry."
                )
        elif (self.duration is None) == (self.stop_condition is None):
            raise ValueError(
                "Exactly one of duration or stop_condition must be set for CONSTANT/POISSON load types "
                "(or stop_conditions, with or without duration)"
            )
        # Built here so a bad stop_condition fails at config load; Predicate raises
        # ValueError with the precise reason and pydantic surfaces it as-is. The
        # stop_conditions entries are compiled first, so an error names the entry.
        rules = self.stop_rules
        predicate = self.predicate
        if (self.rate is None) == (self.request_interval is None):
            raise ValueError("Exactly one of rate or request_interval must be set for CONSTANT/POISSON load types")
        # Validate rate or request_interval over the window the predicate fixed.
        # Random request_interval stages are validated deterministically without
        # sampling so config validity never depends on a random draw and LoadConfig
        # can attach base_seed before the schedule is drawn.
        if self.request_interval is not None:
            duration = predicate.boundary
            expression = self._build_request_interval_expression(duration)
            if expression.is_random:
                validate_random_request_interval(expression, duration)
                max_possible = max_possible_random_requests(expression, duration)
                expected_count = expected_random_request_count(expression, duration)
                for rule in rules:
                    field = "stop_condition" if self.stop_conditions is None else f"stop_conditions[{rule.name}]"
                    for term in rule.predicate.terms.values():
                        if term.sent_stop is None:
                            continue
                        if max_possible is not None and term.sent_stop > max_possible:
                            raise ValueError(
                                f"{field} term {term.source!r} reads requests up to {term.sent_stop}, but the stage can "
                                f"send at most {max_possible} by its {duration:g}s deadline, so the term would never have a value."
                            )
                        if expected_count is not None and term.sent_stop > expected_count:
                            logger.warning(
                                "%s term %r reads requests up to %d, while request_interval %r expects about %.1f "
                                "requests by its %gs deadline, so the term may not have a value.",
                                field,
                                term.source,
                                term.sent_stop,
                                self.request_interval,
                                expected_count,
                                duration,
                            )
                return self
        sends = self.expected_requests
        for rule in rules:
            field = "stop_condition" if self.stop_conditions is None else f"stop_conditions[{rule.name}]"
            for term in rule.predicate.terms.values():
                if term.sent_stop is not None and term.sent_stop > sends:
                    raise ValueError(
                        f"{field} term {term.source!r} reads requests up to {term.sent_stop}, but the stage sends "
                        f"{sends} by its {predicate.boundary:g}s deadline, so the term would never have a value."
                    )
        return self

    @property
    def stop_settings(self) -> StopConditionConfig:
        """The whole stop condition in its object form: as given, a string with the default hold, or ``t >= duration``.

        With ``stop_conditions`` it is the entries joined by ``|`` (and
        ``t >= duration`` when set), the condition that holds once any entry
        does. Each entry's own hold is in :attr:`stop_rules`.
        """
        if isinstance(self.stop_condition, StopConditionConfig):
            return self.stop_condition
        if self.stop_conditions is not None:
            clauses = [f"({condition.condition})" for condition in self.stop_conditions]
            if self.duration is not None:
                clauses.append(f"(t >= {self.duration})")
            return StopConditionConfig(condition=" | ".join(clauses))
        source = self.stop_condition if self.stop_condition is not None else f"t >= {self.duration}"
        return StopConditionConfig(condition=source)

    @property
    def predicate(self) -> Predicate:
        """The stage's stop condition: ``stop_condition`` as written, ``stop_conditions`` joined, or ``t >= duration``.

        Rebuilt whenever its source string changes, because pydantic does not
        re-run validators when a field is assigned after construction.
        """
        source = self.stop_settings.condition
        if self._predicate is None or self._predicate.raw != source:
            name = "stop_conditions" if self.stop_conditions is not None else "stop_condition"
            self._predicate = Predicate(source, name=name)
        return self._predicate

    @property
    def stop_rules(self) -> List[StopRule]:
        """The stage's stop conditions in evaluation order, each with its name and hold.

        One rule named ``stop_condition`` for ``stop_condition`` or ``duration``,
        or one per ``stop_conditions`` entry, each compiled against the stage's
        deadline (see :func:`_compile_stop_conditions`).
        """
        if self.stop_conditions is None:
            return [StopRule(name=SINGLE_STOP_REASON, predicate=self.predicate, hold=self.stop_settings.hold)]
        source = (self.duration, *((c.name, c.condition, c.hold) for c in self.stop_conditions))
        if self._stop_rules is None or self._stop_rules_source != source:
            self._stop_rules = _compile_stop_conditions(self.stop_conditions, self.duration)
            self._stop_rules_source = source
        return self._stop_rules

    @property
    def effective_duration(self) -> float:
        """Length of the dispatch window in seconds: the predicate's proven deadline.

        On time alone the condition is false before the boundary and holds from
        it onward, so the load generator schedules against it exactly. A
        condition over measured terms can end the stage before it, never after.
        """
        return self.predicate.boundary

    @property
    def rate_schedule(self) -> RateSchedule:
        """The stage's rate integrated over its dispatch window.

        A number compiles to a constant expression, so the load generator only
        ever reads the schedule. Rebuilt whenever the rate or the window
        changes, for the same reason as :attr:`predicate`.
        """
        if self.rate is None:
            raise ValueError("The stage sets request_interval, not rate, so it has no rate schedule.")
        duration = self.effective_duration
        cached = self._rate_schedule
        if cached is None or cached.rate.raw != self.rate or cached.duration != duration:
            # checked ahead of the bounds, so a random rate gets the rate's own message
            if isinstance(self.rate, str) and Expression(self.rate).is_random:
                raise ValueError(random_rate_error(self.rate))
            try:
                expression = Expression(self.rate, allow_random=False, minimum=0, duration=duration)
            except TypeError as exc:
                raise ValueError(f"Rate {self.rate!r} is not real.") from exc
            self._rate_schedule = RateSchedule(expression, duration)
        assert self._rate_schedule is not None
        return self._rate_schedule

    @property
    def request_schedule(self) -> RequestSchedule:
        """The stage's arrival times, drawn from ``request_interval`` over its dispatch window.

        Drawn once and kept, so the request count read before the run is the
        count the run dispatches. Redrawn only when the request_interval or the
        window changes, for the same reason as :attr:`predicate`.
        """
        if self.request_interval is None:
            raise ValueError("The stage sets rate, not request_interval, so it has no arrival schedule.")
        duration = self.effective_duration
        cached = self._request_schedule
        if cached is None or cached.request_interval.raw != self.request_interval or cached.duration != duration:
            expression = self._build_request_interval_expression(duration)
            rng: Optional[np.random.Generator] = None
            if expression.is_random:
                if self._schedule_seed is None:
                    self._schedule_seed = int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0])
                rng = np.random.default_rng(self._schedule_seed)
            self._request_schedule = RequestSchedule(expression, duration, rng=rng)
        assert self._request_schedule is not None
        return self._request_schedule

    @property
    def schedule(self) -> Union[RateSchedule, RequestSchedule]:
        """What the load generator dispatches against: whichever of the two the stage sets."""
        return self.request_schedule if self.request_interval is not None else self.rate_schedule

    @property
    def expected_requests(self) -> int:
        """Requests the stage dispatches: the rate integrated over the window, truncated,
        or the number of request_interval gaps that fit in it."""
        return self.schedule.expected_requests

    @property
    def mean_rate(self) -> float:
        """Average rate over the window; equals ``rate`` when the rate is a number."""
        return self.schedule.mean_rate

    @property
    def rate_is_zero(self) -> bool:
        """True when the rate is zero for the whole stage, so the stage sends zero requests."""
        return self.rate is not None and self.rate_schedule.total <= 0

    @property
    def zero_requests_reason(self) -> Optional[str]:
        """Why the stage sends zero requests, for a warning, or None when it sends some.

        Set for a rate that is zero for the whole stage, a rate whose area over
        the stage is less than one request, a request_interval that is infinite
        for the whole stage, and a request_interval none of whose gaps fit in
        the stage.
        """
        return self.schedule.zero_requests_reason


class ConcurrentLoadStage(LoadStage):
    """Load stage for CONCURRENT load type."""

    num_requests: int = Field(..., gt=0, description="Number of requests to send")
    concurrency_level: Union[int, str] = Field(
        ...,
        # int first, so a quoted count such as "4" stays the integer it was before expressions
        union_mode="left_to_right",
        description="Concurrency level: an integer, or an expression of stage time t such as "
        "'floor(Min(1 + t/6, 64))', a piecewise-linear line under floor() or ceiling() or a step function of whole "
        "numbers. At least 1. See docs/config.md#concurrency-expressions.",
    )

    # These fields are set at runtime for load generation but should not be configured
    rate: Optional[float] = Field(None, description="Set at runtime for load generation")
    duration: Optional[int] = Field(None, description="Set at runtime for load generation")

    # Compiled from concurrency_level, and rebuilt if it is reassigned (pydantic
    # does not re-validate on assignment).
    _schedule: Optional[ConcurrencySchedule] = PrivateAttr(default=None)

    def __getstate__(self) -> dict[str, object]:
        # Drop the compiled schedule cache so startup yaml.dump logs stay clean
        # and pickle payloads stay minimal; .concurrency_schedule rebuilds it lazily.
        state = dict(super().__getstate__())
        private = state.get("__pydantic_private__")
        if isinstance(private, dict):
            state["__pydantic_private__"] = {k: (None if k == "_schedule" else v) for k, v in private.items()}
        return state

    @model_validator(mode="after")
    def validate_concurrent_fields(self) -> "ConcurrentLoadStage":
        # Allow rate and duration to be set at runtime, but they should start as None
        # No validation needed here since they're set dynamically
        if isinstance(self.concurrency_level, int) and self.concurrency_level < 1:
            raise ValueError(f"concurrency_level must be greater than 0, got {self.concurrency_level}")
        self._schedule = ConcurrencySchedule(self.concurrency_level)
        return self

    @property
    def concurrency_schedule(self) -> ConcurrencySchedule:
        """The concurrency level over stage time; constant for an integer ``concurrency_level``."""
        if self._schedule is None or self._schedule.raw != self.concurrency_level:
            self._schedule = ConcurrencySchedule(self.concurrency_level)
        return self._schedule

    @property
    def peak_concurrency(self) -> int:
        """The highest level the stage reaches; the stage's ``concurrency_level`` when it is an integer."""
        return self.concurrency_schedule.peak


class TraceSessionReplayLoadStage(LoadStage):
    """Load stage for TRACE_SESSION_REPLAY load type.

    A stage runs exactly ``num_sessions`` sessions (a slice of the corpus) at
    ``concurrent_sessions`` concurrency.  A session cursor on ``LoadGenerator``
    advances across stages so each stage draws the next N sessions — mirroring
    how ``get_data()`` advances through data across Standard/Concurrent stages.

    Modes:
    1. Simple concurrency control: set concurrent_sessions (and optionally num_sessions)
    2. Rate-based with concurrency: set concurrent_sessions + session_rate (+ num_sessions)
    """

    # Session concurrency control (REQUIRED)
    concurrent_sessions: int = Field(
        ...,  # Required field
        ge=0,
        description=(
            "Maximum number of sessions active simultaneously. "
            "0 = all sessions active at once (stress test mode). "
            "N > 0 = at most N sessions active; when one completes, next is activated."
        ),
    )

    # Optional rate limiting
    session_rate: Optional[float] = Field(
        None,
        gt=0,
        description="Sessions to start per second (optional, omit for no rate limit)",
    )
    num_sessions: Optional[int] = Field(
        None,
        gt=0,
        description=(
            "Number of sessions to run in this stage. "
            "Draws the next N sessions from the corpus. "
            "None = all remaining sessions."
        ),
    )

    max_stage_duration: Optional[float] = Field(
        None,
        gt=0,
        description=(
            "Wall-clock cap in seconds on how long the stage may run. Omit to run until "
            "all sessions in the stage complete. If exceeded, in-flight sessions are "
            "cancelled, any sessions that had not yet started are dropped, and the stage "
            "exits as FAILED. Sessions left incomplete this way are counted in the stage's "
            "session report as sessions_not_completed_active and "
            "sessions_not_completed_pending."
        ),
    )
    duration: Optional[float] = Field(
        None,
        gt=0,
        description=(
            "Planned run length in seconds. When reached, the stage stops dispatching and "
            "reports COMPLETED rather than FAILED. Sessions still running are cut short and "
            "recorded as truncated: they are kept out of the session success/failure counts "
            "and duration percentiles, while the requests they did complete still count. "
            "In-flight requests finish within load.stage_teardown_grace_seconds and keep "
            "their metrics. Must be shorter than max_stage_duration when both are set. "
            "Whether the stage can fill its whole window depends on the data generator: "
            "otel_trace_replay and synthetic_agentic replay the corpus once it is used up, "
            "while weka_trace_replay builds every session up front and so ends when its "
            "corpus does - grow that corpus (duplicate_sessions_target) to cover the "
            "window. Either way a stage that falls short logs a warning saying by how "
            "much. Optional."
        ),
    )
    stop_condition: Optional[Union[str, StopConditionConfig]] = Field(
        None,
        description=(
            "Condition at which the stage stops admitting sessions, in the same grammar as on constant and "
            "poisson stages, e.g. '(t >= 1800) | (errors >= 10)'. See docs/expressions.md. Reaching it ends "
            "the stage the way duration does: COMPLETED, with sessions still running recorded as truncated. "
            "duration: N is shorthand for stop_condition: 't >= N'. _over_sent windows are rejected, since a "
            "session's events are sent as the requests they wait on finish, not in the order they are queued. "
            "At most one of duration, num_sessions and stop_condition. Optional."
        ),
    )

    model_config = ConfigDict(extra="forbid")

    _predicate: Optional[Predicate] = PrivateAttr(default=None)

    def __getstate__(self) -> dict[str, object]:
        # Predicate holds SymPy AST nodes and a lambdify closure that cannot be
        # pickled and would clutter startup yaml.dump logs; .predicate rebuilds
        # it lazily on demand.
        state = dict(super().__getstate__())
        private = state.get("__pydantic_private__")
        if isinstance(private, dict):
            state["__pydantic_private__"] = {k: (None if k == "_predicate" else v) for k, v in private.items()}
        return state

    @model_validator(mode="before")
    @classmethod
    def fold_deprecated_timeout(cls, data: object) -> object:
        """Normalize the deprecated ``timeout`` spelling into ``max_stage_duration`` (#1123).

        ``timeout`` is no longer a model field, so nothing below config/ can read or warn
        on it: the legacy spelling is folded into the live field here, with the deprecation
        logged once per stage at validation time. Both spellings together are rejected
        rather than one silently winning.
        """
        if not isinstance(data, dict) or "timeout" not in data:
            return data
        data = dict(data)
        timeout = data.pop("timeout")
        if timeout is None:
            return data
        logger.warning("load.stages[].timeout is deprecated; use max_stage_duration instead.")
        if data.get("max_stage_duration") is not None:
            raise ValueError(
                "timeout and max_stage_duration are two spellings of the same wall-clock cap. "
                "Set only max_stage_duration; timeout is deprecated."
            )
        data["max_stage_duration"] = timeout
        return data

    @model_validator(mode="after")
    def validate_trace_session_fields(self) -> "TraceSessionReplayLoadStage":
        # Validate session_rate vs concurrent_sessions
        if self.session_rate is not None and self.concurrent_sessions > 0:
            if self.session_rate > self.concurrent_sessions:
                raise ValueError(
                    f"session_rate ({self.session_rate}) cannot exceed "
                    f"concurrent_sessions ({self.concurrent_sessions}). "
                    f"You can't start sessions faster than the concurrency limit allows."
                )

        # Both fields stop the stage, so together they race, and a count-based win is the
        # exact outcome duration was added to rule out: the stage would report COMPLETED
        # for a time window it stopped short of running. Kept exclusive rather than
        # letting one act as the other's safety net, which is what max_stage_duration is for.
        if self.duration is not None and self.num_sessions is not None:
            raise ValueError(
                "duration and num_sessions cannot both be set: they are two stop conditions, "
                "and whichever stop condition is reached first ends the stage. Running out of "
                "sessions before the deadline would report COMPLETED for a time window that "
                "was never run, which is what duration exists to prevent. Use duration to "
                "bound a stage by time, or num_sessions to bound it by session count; for a "
                "wall-clock safety net on a count-bounded stage, use max_stage_duration."
            )
        if self.stop_condition is not None and (self.duration is not None or self.num_sessions is not None):
            other = "duration" if self.duration is not None else "num_sessions"
            raise ValueError(
                f"stop_condition and {other} cannot both be set: each one ends the stage. "
                "duration: N is shorthand for stop_condition: 't >= N', and a count-bounded stage "
                "that also has a deadline would report COMPLETED for whichever it reached first. "
                "Set one of duration, num_sessions and stop_condition."
            )

        # Built here so a bad stop_condition fails at config load, with Predicate's reason as-is.
        predicate = self.predicate
        if predicate is not None:
            for term in predicate.terms.values():
                if term.sent_stop is not None:
                    raise ValueError(
                        f"stop_condition term {term.source!r} counts requests in the order they were sent, "
                        "which a trace_session_replay stage does not know: a session's events are queued "
                        "together and each is sent once the requests it waits on finish. Use an _over_time "
                        "or _over_last window instead."
                    )

        # duration is the planned stop and reports COMPLETED; max_stage_duration is the
        # failure safety net and reports FAILED. If the net fires first, every
        # duration-bounded run fails and duration silently does nothing, so require a real
        # gap rather than only documenting one. The deprecated timeout spelling was folded
        # into max_stage_duration before field validation, so this covers it too.
        if self.duration is not None and self.max_stage_duration is not None and self.duration >= self.max_stage_duration:
            raise ValueError(
                f"duration ({self.duration}) must be shorter than max_stage_duration "
                f"({self.max_stage_duration}). duration is the planned stop and reports success; "
                f"max_stage_duration is a safety limit that reports FAILED. With "
                f"max_stage_duration <= duration the stage always fails before reaching "
                f"its planned stop."
            )
        if (
            self.stop_condition is not None
            and predicate is not None
            and self.max_stage_duration is not None
            and predicate.boundary >= self.max_stage_duration
        ):
            raise ValueError(
                f"{predicate.label} holds by {predicate.boundary:g}s, which must be shorter "
                f"than max_stage_duration ({self.max_stage_duration}). The condition is the planned stop and "
                f"reports success. max_stage_duration is a safety limit that reports FAILED, so it "
                f"would end every run before the condition could."
            )

        return self

    @property
    def stop_settings(self) -> Optional[StopConditionConfig]:
        """``stop_condition`` in its object form, ``t >= duration``, or None for a stage bounded by session count."""
        if isinstance(self.stop_condition, StopConditionConfig):
            return self.stop_condition
        if self.stop_condition is not None:
            return StopConditionConfig(condition=self.stop_condition)
        if self.duration is not None:
            return StopConditionConfig(condition=f"t >= {self.duration}")
        return None

    @property
    def predicate(self) -> Optional[Predicate]:
        """The stage's stop condition, or None for a stage bounded by session count.

        Rebuilt whenever its source string changes, as on StandardLoadStage.
        """
        settings = self.stop_settings
        if settings is None:
            return None
        if self._predicate is None or self._predicate.raw != settings.condition:
            self._predicate = Predicate(settings.condition, name="stop_condition")
        return self._predicate

    @property
    def effective_duration(self) -> Optional[float]:
        """The stage's deadline in seconds, or None for a stage bounded by session count."""
        predicate = self.predicate
        return predicate.boundary if predicate is not None else None


class BatchJobConfig(StrictBaseModel):
    """One batch job of a BATCH load stage."""

    batch_size: int = Field(..., gt=0, description="Records the batch holds, written to its input file one line each.")
    completion_window: str = Field(
        default="24h",
        description=(
            "Time the server has to finish the batch, sent to POST /v1/batches as given. OpenAI accepts only 24h; "
            "llm-d-batch-gateway accepts any Go duration, such as 30m."
        ),
    )


class BatchLoadStage(LoadStage):
    """Load stage for the BATCH load type: batch jobs submitted together through the OpenAI Batch API.

    Each job uploads its input file, creates its batch, polls it until it ends (completed, failed, expired
    or cancelled) and downloads its output and error files. The stage ends when every job has.
    """

    batches: List[BatchJobConfig] = Field(..., min_length=1, description="Batch jobs this stage submits together.")
    poll_interval_sec: float = Field(default=5.0, gt=0, description="Seconds between status checks of each batch.")


class StageGenType(Enum):
    GEOM = "geometric"
    LINEAR = "linear"


class SweepConfig(StrictBaseModel):
    type: StageGenType = Field(description="How stage rates are spaced up to the saturation rate: 'geometric' or 'linear'.")
    num_requests: int = Field(
        default=2000, description="Number of requests sent in the initial burst used to find the saturation rate."
    )
    timeout: float = Field(default=60, description="Time limit in seconds for the saturation probe stage.")
    num_stages: int = Field(default=5, description="Number of load stages to generate.")
    stage_duration: int = Field(default=180, description="Duration of each generated stage in seconds.")
    saturation_percentile: float = Field(
        default=95, description="Percentile of observed request rates taken as the saturation point."
    )


class MultiLoRAConfig(StrictBaseModel):
    name: str = Field(description="Name of the LoRA adapter to send requests to.")
    split: float = Field(description="Fraction of traffic sent to this adapter. All splits must sum to 1.0.")


class TrafficClass(StrictBaseModel):
    """Weighted traffic class defining correlated per-request headers and metric labels."""

    weight: float = Field(
        ...,
        gt=0.0,
        description="Relative sampling weight for this traffic class (must be positive and finite).",
    )
    headers: dict[str, str] = Field(
        default_factory=dict,
        description="HTTP headers applied to requests sampled into this traffic class.",
    )
    labels: dict[str, str] = Field(
        default_factory=dict,
        description="Labels attached to request metrics for grouping (e.g. --analyze-group-by-labels).",
    )

    @field_validator("weight", mode="before")
    @classmethod
    def reject_bool_weight(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("traffic_classes[].weight must be a number, not a boolean")
        return value

    @model_validator(mode="after")
    def validate_traffic_class(self) -> "TrafficClass":
        if not math.isfinite(self.weight):
            raise ValueError("traffic_classes[].weight must be finite")
        seen_headers: set[str] = set()
        for key in self.headers:
            lower = key.lower()
            if lower in seen_headers:
                raise ValueError(f"Duplicate header key in traffic class (case-insensitive): '{key}'")
            seen_headers.add(lower)
        return self


# The stage model each load type takes. Constant, poisson and trace_replay take StandardLoadStage.
_STAGE_MODELS: dict[LoadType, type[LoadStage]] = {
    LoadType.CONCURRENT: ConcurrentLoadStage,
    LoadType.TRACE_SESSION_REPLAY: TraceSessionReplayLoadStage,
    LoadType.BATCH: BatchLoadStage,
}


def _check_stage_types(
    load_type: LoadType,
    stages: Sequence[LoadStage],
    *,
    has_sweep: bool = False,
) -> None:
    """Raise unless every stage is the model its load type takes.

    Undecorated so mutation testing reaches it: mutmut skips the body of the validator that calls this.
    """
    expected = _STAGE_MODELS.get(load_type, StandardLoadStage)
    if load_type == LoadType.POISSON:
        # request_interval makes the arrival process a per-stage setting.
        # Exponential gaps are a Poisson process over a fixed dispatch window
        # (request count varies), whereas load.type: poisson with workers
        # fixes the request count (rate * duration) and lets the final send
        # time drift. Warn now, remove in a later release.
        logger.warning(
            'load.type: poisson is deprecated. Set request_interval: "Exponential(<rate>)" on each stage '
            "instead of rate, and remove load.type (note: request_interval fixes the stage window so the "
            "request count varies, whereas load.type: poisson with workers sends a fixed rate * duration count)."
        )
    for i, stage in enumerate(stages):
        if not isinstance(stage, expected):
            raise ValueError(
                f"Stage {i}: {load_type.value.upper()} load type requires {expected.__name__}, got {type(stage).__name__}"
            )
        if load_type == LoadType.TRACE_REPLAY and isinstance(stage, StandardLoadStage):
            for field in ("stop_condition", "stop_conditions"):
                if getattr(stage, field) is None:
                    continue
                raise ValueError(
                    f"Stage {i}: {field} has no effect under TRACE_REPLAY, "
                    "where the trace sets when each request is sent. Remove it."
                )
        if load_type == LoadType.TRACE_REPLAY and isinstance(stage, StandardLoadStage) and isinstance(stage.rate, str):
            raise ValueError(
                f"Stage {i}: a rate expression has no effect under TRACE_REPLAY, "
                "where the trace sets when each request is sent. Use a number."
            )
        if load_type == LoadType.POISSON and isinstance(stage, StandardLoadStage) and isinstance(stage.rate, str):
            raise ValueError(
                f"Stage {i}: load.type (poisson) cannot be used alongside a rate expression. "
                "Use load.type 'constant' or omit load.type. "
                'Poisson arrivals are written as request_interval: "Exponential(<rate>)".'
            )
        # legal, since a stage may idle between two others, but worth saying out loud
        if (
            load_type != LoadType.TRACE_REPLAY
            and isinstance(stage, StandardLoadStage)
            and stage.zero_requests_reason is not None
        ):
            logger.warning("Stage %d will send zero requests: %s.", i, stage.zero_requests_reason)
        if load_type == LoadType.TRACE_REPLAY and isinstance(stage, StandardLoadStage) and stage.request_interval is not None:
            raise ValueError(
                f"Stage {i}: request_interval has no effect under TRACE_REPLAY, "
                "where the trace sets when each request is sent. Use rate."
            )
        if load_type == LoadType.POISSON and isinstance(stage, StandardLoadStage) and stage.request_interval is not None:
            raise ValueError(
                f"Stage {i}: request_interval is the arrival process itself, so load.type (poisson) "
                "cannot be used alongside it. Use load.type 'constant' or omit load.type."
            )
        if isinstance(stage, StandardLoadStage) and stage.request_interval is not None and has_sweep:
            raise ValueError(f"Stage {i}: sweep generates rate stages and cannot be combined with request_interval.")


def _check_worker_max_concurrency(load_type: LoadType, worker_max_concurrency: int) -> None:
    """Reject worker_max_concurrency=0 for load types that cannot run open-loop."""
    if worker_max_concurrency == 0 and load_type in (
        LoadType.TRACE_SESSION_REPLAY,
        LoadType.BATCH,
    ):
        raise ValueError(
            f"worker_max_concurrency=0 (unlimited) is not supported for the {load_type.value.upper()} load type; "
            "it applies to constant, poisson and trace_replay loads"
        )


def _check_hard_stop(load_type: LoadType, hard_stop: bool) -> None:
    """Reject hard_stop for load types other than constant and poisson."""
    if hard_stop and load_type not in (LoadType.CONSTANT, LoadType.POISSON):
        raise ValueError(
            f"hard_stop is not supported for the {load_type.value.upper()} load type; it applies to constant and poisson loads"
        )


class LoadConfig(StrictBaseModel):
    type: LoadType = Field(default=LoadType.CONSTANT, description="Load pattern used to schedule requests.")
    interval: float = Field(default=1.0, description="Seconds to wait between stages.")
    stages: Union[
        List[StandardLoadStage], List[ConcurrentLoadStage], List[TraceSessionReplayLoadStage], List[BatchLoadStage]
    ] = Field(default=[], description="Load stages to run in sequence. The stage fields depend on the load type.")
    sweep: Optional[SweepConfig] = Field(
        default=None,
        description="Generate stages automatically up to the server's saturation rate."
        " Not valid for the 'concurrent', 'trace_session_replay' and 'batch' load types.",
    )
    num_workers: int = Field(
        default_factory=default_cpu_count,
        description="Number of worker processes sending requests. Defaults to the cgroup-aware CPU count.",
    )
    worker_max_concurrency: int = Field(
        default=100,
        ge=0,
        description=(
            "Maximum concurrent in-flight requests per worker. Set to 0 for unlimited concurrency "
            "(open-loop dispatch) on constant, poisson, and trace_replay loads; ignored for "
            "concurrent loads (which size concurrency per stage), and not valid for "
            "trace_session_replay or batch loads."
        ),
    )
    worker_max_tcp_connections: int = Field(default=2500, description="Maximum TCP connections per worker.")
    trace: Optional[TraceConfig] = Field(
        default=None, description="Request timing trace to replay. Only used by the 'trace_replay' load type."
    )
    circuit_breakers: List[str] = Field(default=[], description="Names of configured circuit breakers to enable for the run.")
    request_timeout: Optional[float] = Field(default=None, description="Per-request timeout in seconds.")
    request_retries: int = Field(
        default=0,
        ge=0,
        description=(
            "How many extra attempts to make when a request fails before response headers "
            "were obtained -- a connection refused, reset, or dropped from the pool. "
            "Faults raised once a response was established are never retried, since "
            "re-sending could mix or discard token-level measurements; neither are timeouts "
            "or TLS configuration errors, which fail identically on every attempt. A failed "
            "attempt can still have reached the server, so a retry is cheap for the client "
            "but not free for the endpoint. Defaults to 0, preserving the historical "
            "behavior of failing on the first fault. request_timeout applies per attempt, "
            "so worst-case wall time per request becomes "
            "(1 + request_retries) * request_timeout plus backoff."
        ),
    )
    request_retry_backoff_sec: float = Field(
        default=0.5,
        ge=0,
        description=(
            "Base delay before the first retry, in seconds. Each further retry doubles it and "
            "adds jitter, so attempts do not resynchronize into bursts against a server that "
            "is already dropping connections. Ignored when request_retries is 0."
        ),
    )
    hard_stop: bool = Field(
        default=False,
        description=(
            "End every constant and poisson stage at its planned end (start + duration, or "
            "effective_duration when stop_condition/stop_conditions is set) instead of waiting "
            "for all of its requests to finish. At that moment—or immediately when a measured "
            "stop_condition/stop_conditions fires early—nothing more is sent, every request "
            "still in flight is cancelled at once (stage_teardown_grace_seconds is not applied), "
            "and each cancelled request is reported under cancelled (error type "
            "StageTeardownCancelled), beside successes and failures: it is listed in the "
            "per-request output and kept out of latency statistics. Only valid for constant "
            "and poisson loads."
        ),
    )
    stage_teardown_grace_seconds: float = Field(
        default=120.0,
        ge=0,
        description=(
            "How long to let in-flight requests finish after a stage ends or times out, "
            "before they are cancelled. Teardown is bounded: once the grace (plus a fixed "
            "margin) expires, remaining work is force-cancelled and unresponsive workers "
            "are terminated and respawned, so report generation always runs. Set to 0 to "
            "cancel in-flight requests immediately at stage end. A request cancelled this "
            "way is reported under cancelled, beside successes and failures, with error type "
            "StageTeardownCancelled: it is the stage's deadline, not a request_timeout failure "
            "(TimeoutError), and it counts as neither a success nor a failure. The teardown window is "
            "excluded from the stage's reported end_time and metrics windows; it is "
            "reported separately as teardown_duration."
        ),
    )
    lora_traffic_split: Optional[List[MultiLoRAConfig]] = Field(
        default=None, description="Traffic split across LoRA adapters. Splits must sum to 1.0."
    )
    traffic_classes: Optional[List[TrafficClass]] = Field(
        default=None,
        description=(
            "Weighted traffic classes sampled per request to attach correlated HTTP headers and metric labels. "
            "Sampled deterministically from load.base_seed."
        ),
    )
    base_seed: int = Field(
        default_factory=lambda: int(time.time() * 1000),
        description="Base random seed for load generation. Defaults to the current time.",
    )

    @model_validator(mode="after")
    def validate_load_config(self) -> "LoadConfig":
        # Validate that sweep is not used with concurrent, trace session replay or batch load types
        if self.type in (LoadType.CONCURRENT, LoadType.TRACE_SESSION_REPLAY, LoadType.BATCH) and self.sweep is not None:
            raise ValueError(f"Cannot have sweep config with {self.type.value.upper()} load type")

        _check_worker_max_concurrency(self.type, self.worker_max_concurrency)
        _check_hard_stop(self.type, self.hard_stop)

        # Seed request_interval stages deterministically from base_seed and stage
        # index before _check_stage_types inspects stage.zero_requests_reason.
        seed_base = self.base_seed % (1 << 64)
        for stage_index, stage in enumerate(self.stages):
            if isinstance(stage, StandardLoadStage) and stage.request_interval is not None:
                stage_seed = int(np.random.SeedSequence([seed_base, stage_index]).generate_state(1, dtype=np.uint64)[0])
                stage._set_schedule_seed(stage_seed)

        # Validate stage types match load type
        _check_stage_types(
            self.type,
            self.stages,
            has_sweep=self.sweep is not None,
        )

        # Validate multilora traffic split adds up to 1.0 if present
        if self.lora_traffic_split is not None:
            total = sum(config.split for config in self.lora_traffic_split)
            if total != 1.0:
                raise ValueError("MultiLoRA traffic split in load config does not add up to 1.0")

        if self.type == LoadType.BATCH and self.traffic_classes is not None:
            raise ValueError("Cannot have traffic_classes with BATCH load type")

        if self.traffic_classes is not None:
            if len(self.traffic_classes) == 0:
                raise ValueError("load.traffic_classes must be non-empty when set")
            if not math.isfinite(sum(tc.weight for tc in self.traffic_classes)):
                raise ValueError("Sum of load.traffic_classes weights must be finite")

        return self
