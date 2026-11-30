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
"""Checked examples in docs/*.md must be true.

The docs are hand-written, so this test keeps their examples honest. It reads
every markdown file under docs/ and checks two kinds of example:

- a table whose header row is registered in ``CHECKS``: every row must
  recompute to what it claims, or, for a "Rejected ..." table, be rejected;
- the supported-distributions table: it must equal the table generated from
  the code's distribution rows, cell for cell and in order;
- a ```yaml block on the line after ``<!-- checked-example -->``: it must load
  through the config model named by its single top-level key.

Tables with other headers are descriptive and not checked. Each registered
header must appear in some doc, so renaming one can't silently switch its
checks off. A config doc that adds a checked table registers its header here.
"""

import math
import re
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Tuple, Type

import numpy as np
import pytest
import sympy
import yaml
from pydantic import BaseModel, ValidationError

from inference_perf.config import DataConfig, LoadConfig, StandardLoadStage
from inference_perf.config.common import validate_length_expression
from inference_perf.config.datagen.multimodal import ImageDatagenConfig
from inference_perf.observability.metrics.registry import exposition_name
from inference_perf.observability.metrics.sets import ALL_SPECS
from inference_perf.utils.numeric.concurrency_schedule import ConcurrencySchedule
from inference_perf.utils.numeric.expression import DISTRIBUTIONS, SERIES, SIGNALS, Expression, PiecewiseLinear, Predicate
from inference_perf.utils.numeric.expression.distributions import DOCS_HEADER, docs_rows
from inference_perf.utils.numeric.request_schedule import RequestSchedule
from inference_perf.utils.numeric.expression.measured import AGGREGATES, SIGNAL_LABELS, WINDOWS

DOCS = sorted((Path(__file__).resolve().parents[3] / "docs").glob("*.md"))

Row = List[str]


# Splits a markdown table row on unescaped pipes and unescapes '\|'. Input: '| `a \| b` | 60 |'.
# Expected: ['`a | b`', '60'].
def _cells(line: str) -> Row:
    parts = re.split(r"(?<!\\)\|", line.strip().strip("|"))
    return [p.strip().replace("\\|", "|") for p in parts]


# The first backticked value in a cell, or the cell itself. Input: '`t >= 60`'. Expected: 't >= 60'.
def _code(cell: str) -> str:
    match = re.search(r"`([^`]*)`", cell)
    return match.group(1) if match else cell


# A number cell, where 'inf' and '-inf' mean infinity. Input: '-inf'. Expected: float('-inf').
def _number(cell: str) -> float:
    return float(cell.replace("inf", "Infinity"))


# Every table in one doc as (header, rows), skipping the '---' separator row.
def _tables(text: str) -> List[Tuple[Tuple[str, ...], List[Row]]]:
    tables: List[Tuple[Tuple[str, ...], List[Row]]] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        is_header = lines[i].startswith("|") and i + 1 < len(lines) and re.match(r"^\|\s*:?-{3,}", lines[i + 1]) is not None
        if not is_header:
            i += 1
            continue
        header = tuple(_cells(lines[i]))
        rows = []
        i += 2
        while i < len(lines) and lines[i].startswith("|"):
            rows.append(_cells(lines[i]))
            i += 1
        tables.append((header, rows))
    return tables


# Every ```yaml block that directly follows a '<!-- checked-example -->' line.
def _checked_yaml(text: str) -> List[str]:
    return re.findall(r"<!-- checked-example -->\n```yaml\n(.*?)```", text, flags=re.S)


# Mean of 20000 seeded draws must be within 2% of the claimed mean.
def _check_mean(row: Row) -> None:
    expr, claimed = _code(row[0]), float(row[1])
    draws = np.asarray(Expression(expr).sample(rng=np.random.default_rng(0), size=20000))
    assert math.isclose(float(draws.mean()), claimed, rel_tol=0.02), f"{expr}: mean {draws.mean():.4f}, doc says {claimed}"


# Proven bounds must equal the claimed lower and upper bounds.
def _check_bounds(row: Row) -> None:
    expr = _code(row[0])
    assert Expression(expr).bounds == (_number(row[1]), _number(row[2])), f"{expr}: bounds {Expression(expr).bounds}"


# A whole-number example must prove integer-valued, with the claimed bounds. Input: '`Min(Poisson(30), 57)`', 0, 57.
def _check_whole_number(row: Row) -> None:
    expr = _code(row[0])
    assert Expression(expr).is_integer_valued, f"{expr}: not provably whole-numbered"
    _check_bounds(row)


# A condition must become true at the claimed second (2 dp).
def _check_condition(row: Row) -> None:
    condition, ends_at = _code(row[0]), float(row[1])
    assert round(Predicate(condition).boundary, 2) == ends_at, condition


# A condition over measured terms must hold by the claimed second on time alone and be able to hold from the other.
def _check_measured_condition(row: Row) -> None:
    condition, ends_by, can_end_from = _code(row[0]), float(row[1]), float(row[2])
    predicate = Predicate(condition)
    assert (round(predicate.boundary, 2), round(predicate.earliest, 2)) == (ends_by, can_end_from), condition


# A window function example must parse as exactly one term. Input: '`avg_over_last(latency, 100)`'.
def _check_window_function(row: Row) -> None:
    term = _code(row[0])
    assert len(Predicate(f"(t >= 600) | ({term} > 0)").terms) == 1, term


# The runtime metric a spec declares as the form of series or signal `name`, as a scrape names it.
# Input: ("series", "ttft") -> "inference_perf_time_to_first_token_seconds".
def _runtime_metric(attribute: str, name: str) -> str:
    return next(
        exposition_name(spec) for spec in ALL_SPECS if name in (spec.signals if attribute == "signals" else (spec.series,))
    )


# A series row must match the code's SERIES entry: name, report field ('none' for no field), unit and samples,
# say 'none' for labels, since a series takes no selector, and name the runtime metric that declares the series.
def _check_series(row: Row) -> None:
    name = _code(row[0])
    series = SERIES[name]
    assert (series.report_field or "none", series.unit, series.samples) == (_code(row[1]), row[2], row[3]), row
    assert row[4] == "none", row
    with pytest.raises(ValueError):
        Predicate(f'(t >= 600) | ({name}{{status="success"}} > 0)')
    assert _code(row[5]) == _runtime_metric("series", name), row


# A signal row must name a signal the code computes, with the code's description, the labels a condition
# can select it by ('none' when there are none) and its runtime metric.
def _check_signal(row: Row) -> None:
    name = _code(row[0])
    assert SIGNALS[name] == row[1], row
    assert re.findall(r"`([^`]*)`", row[2]) == sorted(SIGNAL_LABELS.get(name, {})), row
    assert row[2] != "" and (row[2] == "none") == (name not in SIGNAL_LABELS), row
    assert _code(row[3]) == _runtime_metric("signals", name), row


# A signal label row must match the code's SIGNAL_LABELS entry and its runtime metric must carry the label.
# Input: ['`completed`', '`status`', '`success`, `failure`, `cancelled`'].
def _check_signal_label(row: Row) -> None:
    name, label = _code(row[0]), _code(row[1])
    assert list(SIGNAL_LABELS[name][label]) == re.findall(r"`([^`]*)`", row[2]), row
    assert label in next(spec.labelnames for spec in ALL_SPECS if name in spec.signals), row


# A signal read example must parse as exactly one term, read from a signal. Input: '`completed offset 60s`'.
def _check_signal_read(row: Row) -> None:
    terms = list(Predicate(f"(t >= 600) | ({_code(row[0])} > 0)").terms.values())
    assert [term.window for term in terms] == ["signal"], row


# An aggregate row must match the code's AGGREGATES entry. Input: ['`count`', 'Number of samples.'].
def _check_aggregate(row: Row) -> None:
    assert AGGREGATES[_code(row[0])] == row[1], row


# A window row names the window as written, '`_over_last`', and must match WINDOWS['last'].
def _check_window(row: Row) -> None:
    assert WINDOWS[_code(row[0]).removeprefix("_over_")] == row[1], row


# A rate over a window of the given seconds must send exactly the claimed requests at the claimed mean (2 dp).
def _check_rate(row: Row) -> None:
    rate, window, requests, mean = _code(row[0]), int(row[1]), int(row[2]), float(row[3])
    stage = StandardLoadStage(rate=rate, duration=window)
    assert (stage.expected_requests, round(stage.mean_rate, 2)) == (requests, mean), f"{rate} over {window}s"


# A rate expression over a window of the given seconds must send its first three requests and its last at
# the claimed stage seconds (3 dp), with no randomness to seed.
def _check_send_times(row: Row) -> None:
    rate, window, first, last = _code(row[0]), int(row[1]), [float(v) for v in row[2].split(",")], float(row[3])
    times = StandardLoadStage(rate=rate, duration=window).rate_schedule.send_times()
    assert [round(float(v), 3) for v in times[:3]] == first, f"{rate} over {window}s"
    assert round(float(times[-1]), 3) == last, f"{rate} over {window}s"


# Breakpoints must equal the claimed comma-separated times. Input: '`Min(1 + t/6, 64)`', '0, 378'.
def _check_breakpoints(row: Row) -> None:
    expr = _code(row[0])
    starts = [round(s.start, 6) for s in PiecewiseLinear(expr).segments]
    assert starts == [float(x) for x in row[1].split(",")], f"{expr}: breakpoints {starts}"


# A concurrency level must start and peak at the claimed levels. Input: '`floor(Min(1 + t/6, 64))`', '1', '64'.
def _check_concurrency(row: Row) -> None:
    schedule = ConcurrencySchedule(_code(row[0]))
    assert (schedule.initial, schedule.peak) == (int(row[1]), int(row[2])), f"{row[0]}: {schedule.initial}, {schedule.peak}"


# A request_interval's 20000 seeded draws must have the claimed mean gap (within 2%) and the
# claimed spread-to-mean ratio (within 0.03). A number has no spread.
def _check_request_interval(row: Row) -> None:
    expr, mean, ratio = _code(row[0]), float(row[1]), float(row[2])
    draws = np.asarray(Expression(expr, minimum=0).sample(rng=np.random.default_rng(0), size=20000))
    assert math.isclose(float(draws.mean()), mean, rel_tol=0.02), f"{expr}: mean {draws.mean():.4f}, doc says {mean}"
    assert math.isclose(float(draws.std() / draws.mean()), ratio, abs_tol=0.03), (
        f"{expr}: ratio {draws.std() / draws.mean():.3f}"
    )


# A request_interval that is not random, over a window of the given seconds, must send exactly the claimed
# requests, the first within 10ms of the claimed second, or 'none' when it sends nothing.
def _check_request_interval_over_time(row: Row) -> None:
    request_interval, window, requests, first = _code(row[0]), int(row[1]), int(row[2]), row[3]
    offsets = StandardLoadStage(request_interval=request_interval, duration=window).request_schedule.offsets
    assert len(offsets) == requests, f"{request_interval} over {window}s"
    if requests == 0:
        assert first == "none", f"{request_interval} over {window}s"
    else:
        assert abs(float(offsets[0]) - float(first)) <= 0.01, f"{request_interval} over {window}s: first at {offsets[0]}"


# A random request_interval over t must send the claimed mean requests (within 2%, over 200 seeded
# schedules), and the area under the named curve over the window must be the claimed area (nearest whole).
def _check_random_request_interval_over_time(row: Row) -> None:
    request_interval, curve, window, mean, area = _code(row[0]), _code(row[1]), int(row[2]), float(row[3]), int(row[4])
    expression = Expression(request_interval, minimum=0, duration=window, time_in_parameters=True)
    counts = [len(RequestSchedule(expression, window, np.random.default_rng(seed)).offsets) for seed in range(200)]
    assert math.isclose(sum(counts) / len(counts), mean, rel_tol=0.02), f"{request_interval}: mean {sum(counts) / len(counts)}"
    assert round(StandardLoadStage(rate=curve, duration=window).rate_schedule.total) == area, f"{curve} over {window}s"


# Which parameters of a distribution may vary with t: 'nothing', 'both', or the one named, as the table of
# distributions has it. A row may name several distributions that share an answer.
def _check_may_vary_with_time(row: Row) -> None:
    names = re.findall(r"`([A-Za-z]+)", row[0])
    assert names, row
    for name in names:
        distribution = DISTRIBUTIONS[name]
        standard = distribution.standard
        free = [p for p in distribution.parameters if standard is not None and p not in standard.fixed]
        if row[1] == "nothing":
            assert free == [], name
        elif row[1] == "both":
            assert free == list(distribution.parameters) and len(free) == 2, name
        else:
            assert free == [_code(row[1])], name
        # and the grammar agrees: every parameter it lists loads with t in it and passes require_valid_draws,
        # and no other parameter may vary with t
        for parameter in distribution.parameters:
            if distribution.takes_list:
                continue
            use = distribution.use([sympy.Symbol("t") + 1 if p == parameter else 1 for p in distribution.parameters])
            if parameter in free:
                use.require_standard()
                if name == "Uniform":
                    args = ["1 + t", "20"] if parameter == "left" else ["1", "2 + t"]
                else:
                    args = ["2 + t" if p == parameter else "2" for p in distribution.parameters]
                Expression(f"{name}({', '.join(args)})", duration=10, time_in_parameters=True).require_valid_draws()
            else:
                with pytest.raises(ValueError, match="cannot vary with t"):
                    use.require_standard()


# Each example in a rejected table must raise when built the way its table says.
def _rejects(build: Callable[[str], object]) -> Callable[[Row], None]:
    def check(row: Row) -> None:
        with pytest.raises((ValueError, ValidationError)):
            build(_code(row[0]))

    return check


CHECKS: Dict[Tuple[str, ...], Callable[[Row], None]] = {
    ("Expression", "Mean"): _check_mean,
    ("Expression", "Lower", "Upper"): _check_bounds,
    ("Condition", "Holds from (s)"): _check_condition,
    ("Condition", "Holds by (s)", "Can hold from (s)"): _check_measured_condition,
    ("Window function", "Reads"): _check_window_function,
    ("Series", "Report field", "Unit", "Samples", "Labels", "Runtime metric"): _check_series,
    ("Signal", "Reads", "Labels", "Runtime metric"): _check_signal,
    ("Signal", "Label", "Values"): _check_signal_label,
    ("Signal read", "Reads"): _check_signal_read,
    ("Aggregate", "Reads"): _check_aggregate,
    ("Window", "Selects"): _check_window,
    ("Rejected expression", "Why"): _rejects(Expression),
    ("Rejected condition", "Why"): _rejects(Predicate),
    ("Rejected insertion_point", "Why"): _rejects(lambda raw: ImageDatagenConfig(insertion_point=raw)),
    ("Whole-number expression", "Lower", "Upper"): _check_whole_number,
    ("Rejected whole-number expression", "Why"): _rejects(validate_length_expression),
    ("Rate", "Window (s)", "Requests", "Mean req/s"): _check_rate,
    ("Rate expression", "Window (s)", "First three sends (s)", "Last send (s)"): _check_send_times,
    ("Rejected rate", "Why"): _rejects(lambda raw: StandardLoadStage(rate=raw, duration=60)),
    ("Piecewise-linear expression", "Breakpoints"): _check_breakpoints,
    ("Rejected piecewise-linear expression", "Why"): _rejects(PiecewiseLinear),
    ("Concurrency level", "Start", "Peak"): _check_concurrency,
    ("Rejected concurrency level", "Why"): _rejects(ConcurrencySchedule),
    ("Request interval", "Mean gap (s)", "Spread / mean", "Arrivals"): _check_request_interval,
    ("Request interval over t", "Window (s)", "Requests", "First request (s)"): _check_request_interval_over_time,
    (
        "Random request interval over t",
        "Curve (req/s)",
        "Window (s)",
        "Mean requests",
        "Area under the curve",
    ): _check_random_request_interval_over_time,
    ("Distribution", "May vary with `t`"): _check_may_vary_with_time,
    ("Rejected request_interval", "Why"): _rejects(lambda raw: StandardLoadStage(request_interval=raw, duration=60)),
}

MODELS: Dict[str, Type[BaseModel]] = {"load": LoadConfig, "data": DataConfig}


def _table_cases() -> List[Tuple[str, Tuple[str, ...], Row]]:
    return [
        (doc.name, header, row)
        for doc in DOCS
        for header, rows in _tables(doc.read_text())
        if header in CHECKS
        for row in rows
    ]


def _yaml_cases() -> List[Tuple[str, str]]:
    return [(doc.name, block) for doc in DOCS for block in _checked_yaml(doc.read_text())]


# Each row of each registered table holds. Test ids name the doc and the row.
@pytest.mark.parametrize(
    ("doc", "header", "row"),
    _table_cases(),
    ids=[f"{d}: {' '.join(r)}" for d, _h, r in _table_cases()],
)
def test_table_example_holds(doc: str, header: Tuple[str, ...], row: Row) -> None:
    CHECKS[header](row)


# Test id per checked YAML block: doc, top-level key and the block's number among that doc's blocks with that key,
# e.g. 'config.md-load-3' for the third 'load:' block in config.md. A block without one 'load' or 'data' key gets
# 'invalid' and fails in the test. The ids hold no newline, so a collected node ID can be passed back to pytest.
def _yaml_case_ids(cases: List[Tuple[str, str]]) -> List[str]:
    ids: List[str] = []
    seen: Counter[Tuple[str, str]] = Counter()
    for doc, block in cases:
        try:
            parsed = yaml.safe_load(block)
        except yaml.YAMLError:
            parsed = None
        key = next(iter(parsed)) if isinstance(parsed, dict) and len(parsed) == 1 else "invalid"
        key = key if key in MODELS else "invalid"
        seen[(doc, key)] += 1
        ids.append(f"{doc}-{key}-{seen[(doc, key)]}")
    return ids


# Each checked YAML block has one top-level key, 'load' or 'data', and loads through that model.
@pytest.mark.parametrize(
    ("doc", "block"),
    _yaml_cases() or [("none", "")],
    ids=_yaml_case_ids(_yaml_cases()) or ["none"],
)
def test_checked_yaml_example_loads(doc: str, block: str) -> None:
    if doc == "none":
        pytest.skip("no checked YAML examples yet")
    parsed = yaml.safe_load(block)
    assert len(parsed) == 1 and next(iter(parsed)) in MODELS, f"{doc}: unexpected top-level keys {list(parsed)}"
    key, value = next(iter(parsed.items()))
    MODELS[key].model_validate(value)


# Every registered header appears in some doc.
def test_every_checked_table_is_present() -> None:
    present = {header for doc in DOCS for header, _rows in _tables(doc.read_text())}
    assert set(CHECKS) <= present, f"missing tables: {set(CHECKS) - present}"


# The series, signal, signal label, aggregate and window tables list every name the code has, not just correct ones:
# a row per key in SERIES, SIGNALS, SIGNAL_LABELS, AGGREGATES and WINDOWS, so adding one to the code without the doc fails here.
@pytest.mark.parametrize(
    ("header", "names"),
    [
        (("Series", "Report field", "Unit", "Samples", "Labels", "Runtime metric"), set(SERIES)),
        (("Signal", "Reads", "Labels", "Runtime metric"), set(SIGNALS)),
        (("Signal", "Label", "Values"), set(SIGNAL_LABELS)),
        (("Aggregate", "Reads"), set(AGGREGATES)),
        (("Window", "Selects"), {f"_over_{window}" for window in WINDOWS}),
    ],
    ids=["series", "signals", "signal labels", "aggregates", "windows"],
)
def test_measured_name_tables_are_complete(header: Tuple[str, ...], names: set[str]) -> None:
    documented = {_code(row[0]) for doc in DOCS for h, rows in _tables(doc.read_text()) if h == header for row in rows}
    assert documented == names, f"undocumented: {names - documented}, unknown: {documented - names}"


# The supported-distributions table in the docs, found by its header, as a list of rows of cells.
def _distribution_tables() -> List[List[Row]]:
    return [rows for doc in DOCS for header, rows in _tables(doc.read_text()) if header == DOCS_HEADER]


# The docs hold one supported-distributions table and it equals the one generated from the code, cell for cell
# and in order, e.g. the row '`Exponential(rate)` | `rate > 0` | `0` | `inf` | no | `1/rate`'.
def test_distribution_table_matches_the_code() -> None:
    tables = _distribution_tables()
    assert len(tables) == 1, f"expected one table with header {DOCS_HEADER}, found {len(tables)}"
    assert tables[0] == [list(row) for row in docs_rows()]


# The table of which parameters may vary with t names every distribution in the code's table once.
def test_may_vary_with_time_table_lists_every_distribution() -> None:
    header = ("Distribution", "May vary with `t`")
    cells = [row[0] for doc in DOCS for h, rows in _tables(doc.read_text()) if h == header for row in rows]
    named = [name for cell in cells for name in re.findall(r"`([A-Za-z]+)", cell)]
    assert sorted(named) == sorted(DISTRIBUTIONS)


# Every row of the code's table is named in the docs table and nothing else is: the first cell of each docs row,
# e.g. 'Normal(mean, std)', is the signature of exactly one row.
def test_distribution_table_lists_every_row() -> None:
    documented = [_code(row[0]) for rows in _distribution_tables() for row in rows]
    assert sorted(documented) == sorted(row.signature for row in DISTRIBUTIONS.values())
