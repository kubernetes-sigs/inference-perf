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
"""Tests for measured terms: the window functions a condition reads.

Parsing pins each accepted spelling to the window it selects and each
rejected one to its message. Evaluation pins every window kind's membership
and unknown rules, and every aggregate against numpy on the same samples.
"""

import math
import random
from typing import Dict, List, Optional

import numpy as np
import pytest

from inference_perf.apis import InferenceInfo, RequestLifecycleMetric, StreamedResponseMetrics
from inference_perf.payloads import RequestMetrics, Text
from inference_perf.reportgen.base import compute_request_latency_metrics, summarize_requests
from inference_perf.utils.numeric.expression import SERIES, SIGNALS, MeasuredState, Observation, Predicate, Term
from inference_perf.utils.numeric.expression.measured import AGGREGATES, _TimeEvaluator, _Window, extract_terms


# The only term in a condition built as '(t >= 600) | (<term> > 0)'.
def _term(text: str) -> Term:
    terms = list(Predicate(f"(t >= 600) | ({text} > 0)").terms.values())
    assert len(terms) == 1
    return terms[0]


# The state for one predicate: its terms and its signals.
def _state_of(p: Predicate) -> MeasuredState:
    return MeasuredState(p.terms, p.signals)


# The state for '(t >= 600) | (<term> > 0)', so its one term can be read back.
def _state(text: str) -> MeasuredState:
    return _state_of(Predicate(f"(t >= 600) | ({text} > 0)"))


# The single term's value in a state built by _state.
def _value(state: MeasuredState, now: float) -> float:
    (value,) = state.values(now).values()
    return value


# One successful request that finished at stage time t with the given series values.
def _ok(t: float, sent_index: Optional[int] = None, **values: float) -> Observation:
    return Observation(t=t, values=values, sent_index=sent_index)


class TestParsing:
    # 'quantile_over_time(0.99, ttft[30s])' is a 30 s time window over ttft with q 0.99, no offset, no '@'.
    def test_time_window(self) -> None:
        assert _term("quantile_over_time(0.99, ttft[30s])") == Term("quantile", "ttft", "time", q=0.99, range_s=30.0)

    # PromQL durations add up their parts: 500ms is 0.5, 1m30s is 90, 2h is 7200.
    @pytest.mark.parametrize("duration, seconds", [("500ms", 0.5), ("30s", 30.0), ("1m30s", 90.0), ("2h", 7200.0)])
    def test_durations(self, duration: str, seconds: float) -> None:
        assert _term(f"avg_over_time(latency[{duration}])").range_s == seconds

    # 'offset 10s' and '@ 30' parse in either order: range 10, offset 10, ends at stage second 30.
    @pytest.mark.parametrize("modifiers", ["offset 10s @ 30", "@ 30 offset 10s"])
    def test_offset_and_at(self, modifiers: str) -> None:
        term = _term(f"avg_over_time(latency[10s] {modifiers})")
        assert (term.range_s, term.offset_s, term.at_s) == (10.0, 10.0, 30.0)

    # 'avg_over_last(latency, 100)' is the last 100 latency samples; quantile takes q first: (0.9, ttft, 50).
    def test_last_window(self) -> None:
        assert _term("avg_over_last(latency, 100)") == Term("avg", "latency", "last", last=100)
        assert _term("quantile_over_last(0.9, ttft, 50)") == Term("quantile", "ttft", "last", q=0.9, last=50)

    # 'avg_over_sent(ttft, 10, 30)' is requests 10 up to 30 in dispatch order (the 11th to 30th sent).
    def test_sent_window(self) -> None:
        assert _term("avg_over_sent(ttft, 10, 30)") == Term("avg", "ttft", "sent", sent_start=10, sent_stop=30)

    # Every aggregate name parses with every window.
    @pytest.mark.parametrize("aggregate", AGGREGATES)
    def test_every_aggregate(self, aggregate: str) -> None:
        q = "0.5, " if aggregate == "quantile" else ""
        assert _term(f"{aggregate}_over_last({q}latency, 5)").aggregate == aggregate

    # The same term written twice, even with different spacing, is one symbol evaluated once.
    def test_repeated_term_is_one_symbol(self) -> None:
        p = Predicate("(t >= 600) | (avg_over_last(ttft, 5) > 2) | (avg_over_last(ttft,5) < 0.1)")
        assert len(p.terms) == 1

    # Each term in '... (avg_over_last(ttft, 20) > 2*avg_over_sent(ttft, 10, 30))' gets its own symbol.
    def test_two_terms_in_one_comparison(self) -> None:
        p = Predicate("(t >= 900) | (avg_over_last(ttft, 20) > 2*avg_over_sent(ttft, 10, 30))")
        assert sorted(term.window for term in p.terms.values()) == ["last", "sent"]

    # A term's source is the text as written, for logs and errors.
    def test_source_is_the_text_as_written(self) -> None:
        assert _term("avg_over_time(latency[10s]  offset 5s)").source == "avg_over_time(latency[10s]  offset 5s)"

    # extract_terms swaps each term for a placeholder SymPy can parse: '(t >= 1) | (_term0 > 2)'.
    def test_extract_terms_rewrites_the_string(self) -> None:
        rest, terms = extract_terms("(t >= 1) | (avg_over_last(ttft, 5) > 2)")
        assert rest == "(t >= 1) | (_term0 > 2)"
        assert list(terms) == ["_term0"]

    # Each malformed term or leftover PromQL syntax raises with a message naming the problem.
    # A condition that does not start with '(t' is wrapped as '(t >= 600) | (<condition>)'.
    @pytest.mark.parametrize(
        "condition, message",
        [
            ("median_over_time(ttft[30s]) > 2", r"For a median use quantile\(0\.5"),
            ("rate_over_time(ttft[30s]) > 2", "unknown aggregate 'rate'"),
            ("avg_over_window(ttft[30s]) > 2", "unknown window 'window'"),
            ("avg_over_time(foo[30s]) > 2", "unknown series 'foo'"),
            ("avg_over_last(itl, 5) > 2", "unknown series 'itl'"),
            ("avg_over_time(time_to_first_token[30s]) > 2", "'time_to_first_token' is 'ttft'"),
            ("avg_over_time(ttft[30s:5s]) > 2", "subqueries"),
            ("avg_over_time(ttft[30]) > 2", "not a duration"),
            ("avg_over_time(ttft[1.5m]) > 2", "not a duration"),
            ("avg_over_time(ttft[0s]) > 2", "longer than zero"),
            ("avg_over_time(ttft[10s] offset 1s offset 2s) > 2", "two offsets"),
            ("avg_over_time(ttft[10s] @ 1 @ 2) > 2", "two '@'"),
            ("avg_over_time(ttft[10s] @ start()) > 2", "stage second the range ends at"),
            ("avg_over_time(ttft[10s] @ 1700000000x) > 2", "stage second the range ends at"),
            ("avg_over_time(ttft[10s] foo) > 2", "expected 'offset <duration>'"),
            ("sum_over_time(error[60s] @ 30) > 2", "start before the stage"),
            ("sum_over_time(error[20s] @ 30 offset 20s) > 2", "start before the stage"),
            ("avg_over_time(ttft) > 2", "needs a range selector"),
            ("avg_over_time(ttft[10s], latency[10s]) > 2", "takes one range selector"),
            ("quantile_over_time(ttft[30s]) > 2", "quantile takes the quantile first"),
            ("quantile_over_time(1.5, ttft[30s]) > 2", "between 0 and 1"),
            ("avg_over_last(ttft, 0) > 2", "positive count"),
            ("avg_over_last(ttft) > 2", "positive count"),
            ("avg_over_sent(ttft, 30, 10) > 2", "two increasing request positions"),
            ("avg_over_last(ttft, Min(5, 6)) > 2", "constants and a series"),
            ("(t >= 600) | avg_over_last(ttft, 5", "no closing parenthesis"),
            ("ttft[30s] > 2", "outside a window function"),
            ("(avg_over_last(ttft, 5) > 2) or (t >= 600)", "logical keyword"),
            ("(t >= 600) | (avg_over_last(ttft, 5) > 2) and (t >= 1)", "logical keyword"),
            ("_term0 > 2", "reserved for window functions"),
        ],
    )
    def test_rejected(self, condition: str, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            Predicate(condition if condition.startswith("(t") or " or " in condition else f"(t >= 600) | ({condition})")

    # A bare series name is not a symbol; the error says to wrap it in a window function.
    def test_bare_series_points_at_a_window_function(self) -> None:
        with pytest.raises(ValueError, match=r"'ttft' is a series: read it through a window function"):
            Predicate("(t >= 600) | (ttft > 2)")

    # A report field name as a bare symbol gets the short-name hint.
    def test_report_name_points_at_the_short_name(self) -> None:
        with pytest.raises(ValueError, match=r"Series use short names: 'request_latency' is 'latency'"):
            Predicate("(t >= 600) | (request_latency > 2)")

    # A parse error names the condition as written, '(avg_over_last(ttft, 5) > 2) |', not the '_term0' placeholder.
    def test_parse_error_shows_the_source_text(self) -> None:
        with pytest.raises(
            ValueError, match=r"Could not parse predicate '\(t >= 600\) \| \(avg_over_last\(ttft, 5\) > 2\) \|'"
        ):
            Predicate("(t >= 600) | (avg_over_last(ttft, 5) > 2) |")

    # 't + 0*avg_over_last(ttft, 5)' folds the term away; terms and measured_symbols are both empty.
    def test_eliminated_term_is_dropped(self) -> None:
        p = Predicate("(t >= 600) | (t + 0*avg_over_last(ttft, 5) >= 300)")
        assert p.terms == {}
        assert p.measured_symbols == frozenset()
        assert (p.boundary, p.earliest) == (300.0, 300.0)


class TestProof:
    # '(t >= 600) | (quantile_over_time(0.99, ttft[30s]) > 2)' holds by 600 and can hold from 0.
    def test_or_with_a_term(self) -> None:
        p = Predicate("(t >= 600) | (quantile_over_time(0.99, ttft[30s]) > 2)")
        assert (p.boundary, p.earliest) == (600.0, 0.0)

    # '((t >= 60) & (avg_over_last(latency, 50) > 1)) | (t >= 600)' holds by 600 and can hold from 60.
    def test_term_gated_by_time(self) -> None:
        p = Predicate("((t >= 60) & (avg_over_last(latency, 50) > 1)) | (t >= 600)")
        assert (p.boundary, p.earliest) == (600.0, 60.0)

    # A 't > 0' gate is open at 0: '(t >= 600) | ((t > 0) & (errors > 10))' holds by 600 and can hold from 0.
    def test_gate_open_at_zero(self) -> None:
        p = Predicate("(t >= 600) | ((t > 0) & (errors > 10))")
        assert (p.boundary, p.earliest) == (600.0, 0.0)

    # With the term true, '(t >= 600) | ((t < 300) & (errors > 10))' lapses between 300 and 600: rejected.
    def test_lapsing_once_true_is_rejected(self) -> None:
        with pytest.raises(ValueError, match=r"holds only on \[0, 300\) or \[600, infinity\) once its measured values hold"):
            Predicate("(t >= 600) | ((t < 300) & (errors > 10))")

    # The compiled condition agrees with the proof: with no values it holds at 600 and not at 599.4 or 0.
    def test_compiled_condition_agrees_with_proof(self) -> None:
        p = Predicate("((t >= 60) & (avg_over_last(latency, 50) > 1)) | (t >= 600)")
        assert p.holds(p.boundary, {})
        assert not p.holds(0.999 * p.boundary, {})
        assert not p.holds(0.0, {})
        assert p.holds(p.earliest, {"_term0": 2.0})
        assert not p.holds(0.999 * p.earliest, {"_term0": 2.0})

    # Signals are measured too: '(t >= 300) | (errors >= 10)' holds by 300 and can hold from 0.
    def test_signal(self) -> None:
        p = Predicate("(t >= 300) | (errors >= 10)")
        assert (p.boundary, p.earliest) == (300.0, 0.0)
        assert p.signals == frozenset({"errors"})

    # A condition that cannot hold on time alone is rejected: a term alone, and a term ANDed with time.
    @pytest.mark.parametrize(
        "condition, message",
        [
            ("avg_over_last(ttft, 5) > 2", "must also hold on time alone"),
            ("(t >= 60) & (avg_over_last(ttft, 5) > 2)", "never holds on time alone"),
        ],
    )
    def test_must_hold_on_time_alone(self, condition: str, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            Predicate(condition)

    # A missing or NaN measured value makes its comparison false; the time part still decides.
    def test_unknown_value_is_false(self) -> None:
        p = Predicate("(t >= 600) | (errors >= 10)")
        assert not p.holds(10.0)
        assert not p.holds(10.0, {"errors": math.nan})
        assert p.holds(10.0, {"errors": 10.0})
        assert p.holds(600.0)


class TestWindow:
    # Random adds and removes; after every step each aggregate equals numpy on the samples left.
    @pytest.mark.parametrize("aggregate", AGGREGATES)
    def test_matches_numpy_under_churn(self, aggregate: str) -> None:
        rng = random.Random(0)
        q = 0.37
        window = _Window(aggregate, q)
        held: List[float] = []
        for _ in range(2000):
            if held and rng.random() < 0.45:
                window.remove(held.pop(rng.randrange(len(held))))
            else:
                value = rng.lognormvariate(0.0, 1.0)
                held.append(value)
                window.add(value)
            arr = np.asarray(held)
            expected = {
                "avg": arr.mean() if held else math.nan,
                "min": arr.min() if held else math.nan,
                "max": arr.max() if held else math.nan,
                "sum": arr.sum() if held else math.nan,
                "count": float(len(held)) if held else math.nan,
                "stddev": arr.std() if held else math.nan,
                "quantile": np.quantile(arr, q) if held else math.nan,
            }[aggregate]
            got = window.value()
            assert (math.isnan(got) and math.isnan(expected)) or math.isclose(got, expected, rel_tol=1e-9, abs_tol=1e-9)

    # count, min, max and quantile never read the exact sums, so adding 1e300 twice leaves them at 0.
    @pytest.mark.parametrize("aggregate", ["count", "min", "max", "quantile"])
    def test_unread_sums_are_not_kept(self, aggregate: str) -> None:
        window = _Window(aggregate, 0.5)
        window.add(1e300)
        window.add(1e300)
        assert (window._sum, window._sumsq) == (0, 0)
        assert window.value() == (2.0 if aggregate == "count" else 1e300)

    # Equal samples have a stddev of exactly 0, not float noise, because the sums are exact integers.
    def test_constant_samples_have_zero_stddev(self) -> None:
        window = _Window("stddev", None)
        for _ in range(1000):
            window.add(1.1)
        assert window.value() == 0.0

    # Quantile 0 is the minimum and 1 the maximum; 0.5 of [1, 2, 3, 4] interpolates to 2.5, as PromQL and numpy do.
    def test_quantile_ends_and_interpolation(self) -> None:
        values = [4.0, 1.0, 3.0, 2.0]
        for q, expected in ((0.0, 1.0), (1.0, 4.0), (0.5, 2.5)):
            window = _Window("quantile", q)
            for v in values:
                window.add(v)
            assert window.value() == expected

    # Removal is exact: add 1e9 and 1, remove 1e9, and the avg and stddev are exactly 1 and 0.
    def test_removal_is_exact(self) -> None:
        for aggregate, expected in (("avg", 1.0), ("stddev", 0.0)):
            window = _Window(aggregate, None)
            window.add(1e9)
            window.add(1.0)
            window.remove(1e9)
            assert window.value() == expected

    # A non-finite value is dropped: latencies [inf, 2.0] average to 2.0 over a window of 1.
    def test_non_finite_values_are_dropped(self) -> None:
        state = _state("avg_over_last(latency, 1)")
        state.observe(_ok(1.0, latency=math.inf), 1.0)
        assert math.isnan(_value(state, 1.0))
        state.observe(_ok(2.0, latency=2.0), 2.0)
        assert _value(state, 2.0) == 2.0


class TestTimeWindow:
    # 'avg_over_time(latency[10s])' is unknown until t = 10 (the range must lie inside the stage), then averages.
    def test_unknown_until_range_inside_stage(self) -> None:
        state = _state("avg_over_time(latency[10s])")
        state.observe(_ok(2.0, latency=1.0), 2.0)
        assert math.isnan(_value(state, 9.9))
        assert _value(state, 10.0) == 1.0

    # Samples at 1, 5 and 9 s with a 10 s range: at t=10 all three count; at t=12 the one at 1 s has left (range is (2, 12]).
    def test_samples_leave_after_range(self) -> None:
        state = _state("count_over_time(latency[10s])")
        for t in (1.0, 5.0, 9.0):
            state.observe(_ok(t, latency=1.0), t)
        assert _value(state, 10.0) == 3.0
        assert _value(state, 12.0) == 2.0

    # The range is right-closed: a sample that finished exactly at the range's end is in it, with and without offset.
    @pytest.mark.parametrize("modifier, now", [("", 10.0), (" offset 5s", 15.0)])
    def test_range_is_right_closed(self, modifier: str, now: float) -> None:
        state = _state(f"count_over_time(latency[10s]{modifier})")
        state.observe(_ok(10.0, latency=1.0), now)
        assert _value(state, now) == 1.0

    # The range is left-open: a sample exactly range seconds old has left. Sample at 5 s, range 5 s: gone at t=10.
    def test_range_is_left_open(self) -> None:
        state = _state("count_over_time(latency[5s])")
        state.observe(_ok(5.0, latency=1.0), 5.0)
        assert _value(state, 9.99) == 1.0
        assert math.isnan(_value(state, 10.0))

    # 'offset 10s' reads the 10 s before the last 10 s: at t=20, samples in (0, 10] count and the one at 15 s waits.
    def test_offset(self) -> None:
        state = _state("sum_over_time(latency[10s] offset 10s)")
        state.observe(_ok(5.0, latency=1.0), 5.0)
        state.observe(_ok(15.0, latency=100.0), 15.0)
        assert _value(state, 20.0) == 1.0
        assert _value(state, 30.0) == 100.0

    # '@ 30' fixes the range to (20, 30]: unknown before t=30, then fixed; a sample finishing after 30 never enters.
    def test_at_fixes_the_range(self) -> None:
        state = _state("sum_over_time(latency[10s] @ 30)")
        state.observe(_ok(25.0, latency=2.0), 25.0)
        assert math.isnan(_value(state, 29.0))
        assert _value(state, 30.0) == 2.0
        state.observe(_ok(35.0, latency=100.0), 35.0)
        assert _value(state, 500.0) == 2.0

    # A sample that finishes after a fixed '@' end is not kept: 1000 of them leave nothing waiting.
    def test_at_drops_samples_past_its_end(self) -> None:
        state = _state("sum_over_time(latency[10s] @ 30)")
        for i in range(1000):
            state.observe(_ok(31.0 + i, latency=1.0), 31.0 + i)
        (evaluator,) = state._evaluators.values()
        assert isinstance(evaluator, _TimeEvaluator) and not evaluator._pending

    # A sample observed late but finished inside the range still counts: it finished at 8 s, observed at 12 s, range (2, 12].
    def test_late_observation_counts_by_finish_time(self) -> None:
        state = _state("count_over_time(latency[10s])")
        state.observe(_ok(11.0, latency=1.0), 11.0)
        state.observe(_ok(8.0, latency=1.0), 12.0)
        assert _value(state, 12.0) == 2.0

    # A range with no samples yet is unknown, not zero: count over an empty but full range is NaN.
    def test_empty_range_is_unknown(self) -> None:
        state = _state("count_over_time(latency[10s])")
        assert math.isnan(_value(state, 50.0))


class TestLastWindow:
    # 'avg_over_last(latency, 3)' is unknown with 2 samples, then the mean of the newest 3: [1, 2, 3] -> 2, then [2, 3, 10] -> 5.
    def test_slides_over_the_last_n(self) -> None:
        state = _state("avg_over_last(latency, 3)")
        state.observe(_ok(1.0, latency=1.0), 1.0)
        state.observe(_ok(2.0, latency=2.0), 2.0)
        assert math.isnan(_value(state, 2.0))
        state.observe(_ok(3.0, latency=3.0), 3.0)
        assert _value(state, 3.0) == 2.0
        state.observe(_ok(4.0, latency=10.0), 4.0)
        assert _value(state, 4.0) == 5.0

    # A request without the series adds nothing: a failed request has no latency, so 2 successes never fill a window of 3.
    def test_requests_without_the_series_do_not_count(self) -> None:
        state = _state("avg_over_last(latency, 3)")
        state.observe(_ok(1.0, latency=1.0), 1.0)
        state.observe(Observation(t=2.0, failed=True), 2.0)
        state.observe(_ok(3.0, latency=1.0), 3.0)
        assert math.isnan(_value(state, 3.0))

    # error is 1 for a failed request and 0 otherwise: 1 failure in 4 is an error rate of 0.25.
    def test_error_series_follows_failed(self) -> None:
        state = _state("avg_over_last(error, 4)")
        for i, failed in enumerate((False, True, False, False)):
            state.observe(Observation(t=float(i), failed=failed), float(i))
        assert _value(state, 4.0) == 0.25


class TestSentWindow:
    # 'avg_over_sent(latency, 1, 3)' waits for requests 1 and 2 in any finish order, ignoring 0 and 3, then averages them.
    def test_waits_for_every_request_in_range(self) -> None:
        state = _state("avg_over_sent(latency, 1, 3)")
        state.observe(_ok(1.0, sent_index=2, latency=4.0), 1.0)
        state.observe(_ok(2.0, sent_index=0, latency=100.0), 2.0)
        state.observe(_ok(3.0, sent_index=3, latency=100.0), 3.0)
        assert math.isnan(_value(state, 3.0))
        state.observe(_ok(4.0, sent_index=1, latency=2.0), 4.0)
        assert _value(state, 4.0) == 3.0

    # A failed request in range counts as finished but has no latency: requests 0 (2.0) and 1 (failed) give 2.0.
    def test_failed_request_completes_without_a_sample(self) -> None:
        state = _state("avg_over_sent(latency, 0, 2)")
        state.observe(_ok(1.0, sent_index=0, latency=2.0), 1.0)
        state.observe(Observation(t=2.0, failed=True, sent_index=1), 2.0)
        assert _value(state, 2.0) == 2.0

    # The same index twice counts once: request 0 (2.0) seen twice, then request 1 (8.0), averages to 5.0, not 4.0.
    def test_duplicate_index_counts_once(self) -> None:
        state = _state("avg_over_sent(latency, 0, 2)")
        state.observe(_ok(1.0, sent_index=0, latency=2.0), 1.0)
        state.observe(_ok(2.0, sent_index=0, latency=2.0), 2.0)
        assert math.isnan(_value(state, 2.0))
        state.observe(_ok(3.0, sent_index=1, latency=8.0), 3.0)
        assert _value(state, 3.0) == 5.0

    # A request without a sent_index cannot be placed and is ignored by _over_sent terms.
    def test_no_index_is_ignored(self) -> None:
        state = _state("avg_over_sent(latency, 0, 1)")
        state.observe(_ok(1.0, latency=2.0), 1.0)
        assert math.isnan(_value(state, 1.0))


class TestSignals:
    # completed and errors count every finished request: 3 finished, 1 failed.
    def test_counters(self) -> None:
        state = _state_of(Predicate("(t >= 600) | (errors > completed)"))
        state.observe(_ok(1.0), 1.0)
        state.observe(Observation(t=2.0, failed=True), 2.0)
        state.observe(_ok(3.0), 3.0)
        assert state.values(3.0) == {"completed": 3.0, "errors": 1.0}

    # since_last_completion counts from the stage start before any request finishes, and from the latest finish after.
    def test_since_last_completion(self) -> None:
        state = _state_of(Predicate("(t >= 600) | (since_last_completion > 30)"))
        assert state.values(31.0) == {"since_last_completion": 31.0}
        state.observe(_ok(40.0), 41.0)
        assert state.values(50.0) == {"since_last_completion": 10.0}

    # in_flight comes from the caller; without it the comparison is unknown and false.
    def test_in_flight_from_caller(self) -> None:
        p = Predicate("(t >= 600) | (in_flight > 5)")
        state = _state_of(p)
        assert math.isnan(state.values(1.0)["in_flight"])
        assert not p.holds(1.0, state.values(1.0))
        assert p.holds(1.0, state.values(1.0, in_flight=6))

    # Only the signals a condition reads are computed: a condition on errors gets no completed entry.
    def test_only_read_signals(self) -> None:
        state = _state_of(Predicate("(t >= 600) | (errors > 1)"))
        assert set(state.values(1.0)) == {"errors"}


# One request cancelled at stage teardown that finished at stage time t.
def _cancelled(t: float) -> Observation:
    return Observation(t=t, failed=True, cancelled=True)


class TestSignalReads:
    # completed{status="failure"} is one term read from the completed signal with that label and no offset.
    def test_selector(self) -> None:
        term = _term('completed{status="failure"}')
        assert (term.window, term.signal, term.labels, term.offset_s) == ("signal", "completed", (("status", "failure"),), 0.0)

    # 'completed offset 1m30s' is one term read from completed 90 seconds back, with no label.
    def test_offset(self) -> None:
        term = _term("completed offset 1m30s")
        assert (term.window, term.signal, term.labels, term.offset_s) == ("signal", "completed", (), 90.0)

    # A selector and an offset combine, with or without spaces around the braces.
    @pytest.mark.parametrize("text", ['completed{status="success"} offset 60s', 'completed { status = "success" }  offset 1m'])
    def test_selector_and_offset(self, text: str) -> None:
        term = _term(text)
        assert (term.signal, term.labels, term.offset_s, term.source) == ("completed", (("status", "success"),), 60.0, text)

    # The same read written twice is one term, and a different offset is a second one.
    def test_same_read_is_one_term(self) -> None:
        p = Predicate("(t >= 600) | (completed offset 60s > 5) | (completed offset 1m > 9) | (completed offset 30s > 9)")
        assert sorted(term.offset_s for term in p.terms.values()) == [30.0, 60.0]

    # A bare signal next to a selected one stays a signal: the condition has one term and reads errors directly.
    def test_bare_signal_is_not_a_term(self) -> None:
        p = Predicate('(t >= 600) | (errors > 3) | (completed{status="cancelled"} > 0)')
        assert (len(p.terms), p.signals) == (1, frozenset({"errors"}))

    # The '=' inside a selector is not an equality, while 'completed = 5' beside one still is.
    def test_selector_is_not_an_equality(self) -> None:
        Predicate('(t >= 600) | (completed{status="failure"} >= 10)')
        with pytest.raises(ValueError, match="uses equality"):
            Predicate('(t >= 600) | (completed{status="failure"} >= 10) | (completed = 5)')

    # Each malformed read is rejected with a message naming what is wrong.
    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ('completed{status="sucess"}', r"status is one of \['success', 'failure', 'cancelled'\], not 'sucess'"),
            ('completed{session="a1"}', r"'completed' takes \['status'\], not 'session'"),
            ('errors{status="failure"}', "'errors' takes no labels"),
            ('completed{status!="success"}', "only '=' is supported in a selector, not '!='"),
            ('completed{status=~"s.*"}', "only '=' is supported in a selector, not '=~'"),
            ('completed{status="success",status="failure"}', "sets status twice"),
            ("completed{}", 'write a selector as label="value"'),
            ("completed{status=success}", 'write a selector as label="value"'),
            ('latency{status="success"}', "'latency' is a series, so read it through a window function"),
            ('requests{status="success"}', "'requests' is not a signal"),
            ("in_flight offset 30s", r"applies to \['completed', 'errors'\] only"),
            ("since_last_completion offset 30s", r"applies to \['completed', 'errors'\] only"),
            ("completed offset 30", "Signal read 'completed offset 30': '30' is not a duration"),
            ("t offset 30s", "'t' is not a signal"),
        ],
    )
    def test_rejected(self, text: str, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            Predicate(f"(t >= 600) | ({text} > 0)")

    # Braces (individually or paired), stray offsets, or modifiers placed after a window function are rejected
    # cleanly without leaking internal placeholder names.
    @pytest.mark.parametrize(
        ("condition", "message"),
        [
            ('(t >= 600) | ({status="success"} > 0)', "label selector that does not follow a signal"),
            ("(t >= 600) | ({ > 0)", "label selector that does not follow a signal"),
            ("(t >= 600) | (} > 0)", "label selector that does not follow a signal"),
            ("(t >= 600) | (completed offset > 0)", "'offset' that does not follow a range or a signal"),
            ("(t >= 600) | (avg_over_time(ttft[30s]) offset 10s > 2)", "after a window function"),
        ],
    )
    def test_stray_syntax_is_rejected(self, condition: str, message: str) -> None:
        with pytest.raises(ValueError, match=message) as exc:
            Predicate(condition)
        assert "_term" not in str(exc.value)

    # Arithmetic operators immediately following an offset duration (no spaces) stay outside the duration token.
    @pytest.mark.parametrize(
        ("expr", "expected"),
        [
            ("(t >= 600) | (completed offset 60s*2 >= 2)", True),
            ("(t >= 600) | (completed offset 60s+10 >= 11)", True),
            ("(t >= 600) | (completed offset 60s/2 >= 1)", False),
        ],
    )
    def test_offset_followed_immediately_by_arithmetic_operator(self, expr: str, expected: bool) -> None:
        p = Predicate(expr)
        state = _state_of(p)
        state.observe(_ok(5.0), 5.0)
        assert p.holds(70.0, state.values(70.0)) is expected

    # Two successes, one failure and one cancellation: each status reads its own count and the bare signal reads all 4.
    def test_selector_counts_one_status(self) -> None:
        p = Predicate(
            '(t >= 600) | (completed{status="success"} + 10*completed{status="failure"} '
            '+ 100*completed{status="cancelled"} + 1000*completed > 0)'
        )
        state = _state_of(p)
        for obs in (_ok(1.0), _ok(2.0), Observation(t=3.0, failed=True), _cancelled(4.0)):
            state.observe(obs, obs.t)
        assert state.readings(4.0) == {
            'completed{status="success"}': 2.0,
            'completed{status="failure"}': 1.0,
            'completed{status="cancelled"}': 1.0,
            "completed": 4.0,
        }

    # A cancelled request is not a failure: errors and completed{status="failure"} both read 1 of 2 non-successes.
    def test_cancelled_is_not_an_error(self) -> None:
        state = _state_of(Predicate('(t >= 600) | (errors + completed{status="failure"} + errors offset 0s > 0)'))
        state.observe(Observation(t=1.0, failed=True), 1.0)
        state.observe(_cancelled(2.0), 2.0)
        assert set(state.values(2.0).values()) == {1.0}

    # Requests finish at 5, 20 and 30. 'completed offset 60s' reads how many had finished 60 s ago:
    # 0 at t=64.9, 1 at t=65, 2 at t=80, 3 at t=90.
    def test_offset_reads_the_count_as_it_was(self) -> None:
        state = _state("completed offset 60s")
        for t in (5.0, 20.0, 30.0):
            state.observe(_ok(t), t)
        assert [_value(state, now) for now in (64.9, 65.0, 80.0, 90.0)] == [0.0, 1.0, 2.0, 3.0]

    # Before the offset lies inside the stage the read has no value, so its comparison is false: NaN at t=59.9, 0 at t=60.
    def test_offset_is_unknown_before_it_lies_in_the_stage(self) -> None:
        p = Predicate("(t >= 600) | (completed offset 60s < 1)")
        state = _state_of(p)
        assert math.isnan(_value(state, 59.9)) and not p.holds(59.9, state.values(59.9))
        assert _value(state, 60.0) == 0.0 and p.holds(60.0, state.values(60.0))

    # A selector and an offset together: of a success at 5 and a failure at 6, only the success had finished 60 s before t=70.
    def test_selector_with_offset(self) -> None:
        state = _state('completed{status="success"} offset 60s')
        state.observe(_ok(5.0), 5.0)
        state.observe(Observation(t=6.0, failed=True), 6.0)
        assert _value(state, 70.0) == 1.0

    # '200 successes and then 60 s': with successes finishing every 0.1 s, the 200th lands at t=20 and the
    # condition first holds at t=80, not at 79.9.
    def test_n_completed_plus_a_wait(self) -> None:
        p = Predicate('(t >= 600) | ((completed{status="success"} offset 60s) >= 200)')
        state = _state_of(p)
        for i in range(1, 301):
            state.observe(_ok(i / 10), i / 10)
        assert not p.holds(79.9, state.values(79.9))
        assert p.holds(80.0, state.values(80.0))

    # The error series skips a cancelled request: after one cancellation a window of 1 is still empty, and one failure fills it.
    def test_error_series_has_no_sample_for_a_cancellation(self) -> None:
        state = _state("count_over_last(error, 1)")
        state.observe(_cancelled(1.0), 1.0)
        assert math.isnan(_value(state, 1.0))
        state.observe(Observation(t=2.0, failed=True), 2.0)
        assert _value(state, 2.0) == 1.0


class TestLevels:
    # in_flight{phase="waiting"} is one term read from in_flight with that label.
    def test_phase_selector(self) -> None:
        term = _term('in_flight{phase="waiting"}')
        assert (term.window, term.signal, term.labels) == ("signal", "in_flight", (("phase", "waiting"),))

    # queued is a phase of its own, not of in_flight, and a level cannot be read in the past.
    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ('in_flight{phase="queued"}', r"phase is one of \['waiting', 'streaming'\], not 'queued'"),
            ('in_flight{status="success"}', r"'in_flight' takes \['phase'\], not 'status'"),
            ('queued{phase="waiting"}', "'queued' takes no labels"),
            ("queued offset 30s", r"applies to \['completed', 'errors'\] only"),
        ],
    )
    def test_rejected(self, text: str, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            Predicate(f"(t >= 600) | ({text} > 0)")

    # With 5 queued, 3 waiting and 1 streaming: each phase reads its own level and in_flight reads 3 + 1.
    def test_phases_come_from_the_caller(self) -> None:
        p = Predicate('(t >= 600) | (queued + in_flight{phase="waiting"} + in_flight{phase="streaming"} + in_flight > 0)')
        state = _state_of(p)
        assert state.readings(1.0, phases={"queued": 5, "waiting": 3, "streaming": 1}) == {
            "queued": 5.0,
            'in_flight{phase="waiting"}': 3.0,
            'in_flight{phase="streaming"}': 1.0,
            "in_flight": 4.0,
        }

    # Without phases every level is unknown, so its comparison is false; in_flight alone still reads the caller's count.
    def test_levels_are_unknown_without_phases(self) -> None:
        p = Predicate('(t >= 600) | (queued > 0) | (in_flight{phase="waiting"} > 0)')
        state = _state_of(p)
        assert all(math.isnan(value) for value in state.values(1.0, in_flight=7).values())
        assert not p.holds(1.0, state.values(1.0, in_flight=7))

    # An in_flight passed by the caller wins over the sum of the phases: 7, not 3 + 1.
    def test_in_flight_from_the_caller_wins(self) -> None:
        state = _state_of(Predicate("(t >= 600) | (in_flight > 0)"))
        assert state.values(1.0, in_flight=7, phases={"waiting": 3, "streaming": 1}) == {"in_flight": 7.0}

    # A stall on unanswered requests only: 4 waiting holds '> 3', and 4 streaming does not.
    def test_condition_on_one_phase(self) -> None:
        p = Predicate('(t >= 600) | (in_flight{phase="waiting"} > 3)')
        state = _state_of(p)
        assert p.holds(1.0, state.values(1.0, phases={"waiting": 4, "streaming": 0}))
        assert not p.holds(1.0, state.values(1.0, phases={"waiting": 0, "streaming": 4}))

    # Partial phase dicts expose only the keys present: {"waiting": 3} leaves bare in_flight (which needs both
    # waiting and streaming) and queued unknown (NaN), while {"queued": 5} populates queued alone.
    def test_partial_phases_dict_leaves_missing_signals_unknown(self) -> None:
        p = Predicate('(t >= 600) | (queued + in_flight{phase="waiting"} + in_flight{phase="streaming"} + in_flight > 0)')
        state = _state_of(p)
        waiting_only = state.readings(1.0, phases={"waiting": 3})
        assert waiting_only['in_flight{phase="waiting"}'] == 3.0
        assert math.isnan(waiting_only['in_flight{phase="streaming"}'])
        assert math.isnan(waiting_only["in_flight"])
        assert math.isnan(waiting_only["queued"])

        queued_only = state.readings(1.0, phases={"queued": 5})
        assert queued_only["queued"] == 5.0
        assert math.isnan(queued_only["in_flight"])


class TestMeasuredState:
    # '(t >= 600) | (avg_over_last(error, 4) > 0.5)' holds on exactly the result that pushes the rate past 0.5.
    def test_holds_on_the_flipping_result(self) -> None:
        p = Predicate("(t >= 600) | (avg_over_last(error, 4) > 0.5)")
        state = _state_of(p)
        results = [False, True, True, False, True]
        held = []
        for i, failed in enumerate(results):
            state.observe(Observation(t=float(i), failed=failed), float(i))
            held.append(p.holds(float(i), state.values(float(i))))
        # Window [F, T, T, F] = 0.5 does not hold; [T, T, F, T] = 0.75 does.
        assert held == [False, False, False, False, True]

    # readings key each value by the term as written, for logs.
    def test_readings_use_source_text(self) -> None:
        state = _state_of(Predicate("(t >= 600) | (avg_over_last(latency, 1) > 2) | (errors > 3)"))
        state.observe(_ok(1.0, latency=5.0), 1.0)
        assert state.readings(1.0) == {"avg_over_last(latency, 1)": 5.0, "errors": 0.0}

    # The clock never goes backwards: reading at 20 then at 5 keeps the time range at its t=20 position.
    def test_clock_does_not_go_backwards(self) -> None:
        state = _state("count_over_time(latency[10s])")
        state.observe(_ok(1.0, latency=1.0), 1.0)
        state.observe(_ok(15.0, latency=1.0), 15.0)
        assert _value(state, 20.0) == 1.0
        assert _value(state, 5.0) == 1.0

    # A condition over t alone has no terms and no signals: its state is empty and t alone decides.
    def test_time_only_condition(self) -> None:
        p = Predicate("t >= 60")
        state = _state_of(p)
        assert state.values(1.0) == {}
        assert not p.holds(59.0, state.values(59.0))
        assert p.holds(60.0, state.values(60.0))

    # A state needs no predicate: 'mean_ttft' = avg_over_last(ttft, 2) over ttft 1 and 3 reads 2, completed reads 2.
    def test_state_without_a_predicate(self) -> None:
        state = MeasuredState({"mean_ttft": _term("avg_over_last(ttft, 2)")}, frozenset({"completed"}))
        state.observe(_ok(1.0, ttft=1.0), 1.0)
        state.observe(_ok(2.0, ttft=3.0), 2.0)
        assert state.values(2.0) == {"mean_ttft": 2.0, "completed": 2.0}

    # A signal the code does not compute is rejected, not left out of values: 'error' is a series, not a signal.
    def test_unknown_signal_is_rejected(self) -> None:
        with pytest.raises(ValueError, match=r"Unknown signal\(s\) \['error'\]"):
            MeasuredState({}, frozenset({"error"}))


# Every series that names a report field names one the report computes: request-level fields
# from compute_request_latency_metrics, and schedule_delay from the load summary.
def test_series_report_fields_exist_in_the_report() -> None:
    metric = RequestLifecycleMetric(
        stage_id=0,
        scheduled_time=0.0,
        start_time=1.0,
        end_time=2.0,
        request_data="",
        info=InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=5)),
            response_metrics=StreamedResponseMetrics(output_tokens=3, output_token_times=[1.2, 1.5, 1.9]),
        ),
        error=None,
    )
    fields = set(compute_request_latency_metrics(metric)) | set(summarize_requests([metric], [50.0]).load_summary)
    named = {s.report_field for s in SERIES.values() if s.report_field is not None}
    assert named <= fields, named - fields


# Series and signals never share a name, so a bare name always means one of them.
def test_series_and_signals_are_disjoint() -> None:
    assert not set(SERIES) & set(SIGNALS)


# Values used by the evaluators are floats whatever the caller passes: an int latency of 2 averages to 2.0.
def test_int_values_are_accepted() -> None:
    state = _state("avg_over_last(latency, 1)")
    values: Dict[str, float] = {"latency": 2}
    state.observe(Observation(t=1.0, values=values), 1.0)
    assert _value(state, 1.0) == 2.0
