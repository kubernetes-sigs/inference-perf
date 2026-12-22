# Expressions

This is the reference for the expression grammar: what an expression can contain, how conditions work, and how value ranges are checked. Config docs that accept an expression link here instead of repeating it.

An expression is a string such as `"Normal(512, 128)"`, `"10 + 5*sin(2*pi*t/60)"` or `"t >= 60"`. It is parsed and validated once, when the config loads, so a bad one fails before the run starts.

Every checked table in this file is verified by `tests/required/docs/test_doc_examples.py`: each row must produce the value it claims, and each rejected example must be rejected. A wrong number here fails CI.

## Where expressions are accepted

| Field | `t` | Random | Rule |
| --- | --- | --- | --- |
| [`data.input_distribution`, `data.output_distribution`](./config.md#data-generation) | no | yes | Whole tokens, see [Whole numbers](#whole-numbers). |
| [`data.shared_prefix.system_prompt_len`, `question_len`, `output_len`](./config.md#data-generation) | no | yes | Whole tokens, see [Whole numbers](#whole-numbers). |
| [`data.conversation_replay` knobs](./conversation_replay.md#configuration-guide) | no | yes | Counts are whole numbers; `tool_call_latency_sec` takes fractions. |
| [`data.synthetic_agentic` knobs and `context_compaction`](./synthetic_agentic.md) | no | yes | Counts are whole numbers; latencies take fractions. |
| [`data.multimodal.*.count`, `data.shared_prefix.multimodal.*.count`](./config.md#multimodal-data-generation) | no | yes | Whole items, see [Whole numbers](#whole-numbers). |
| [`data.multimodal.*.insertion_point`, `data.shared_prefix.multimodal.*.insertion_point`, `data.visionarena.insertion_point`](./config.md#multimodal-data-generation) | no | yes | Provably within [0, 1]. |
| [`load.stages[].rate`](./config.md#rate-expressions) | yes | no | Nonnegative over the stage. Zero for the whole stage sends nothing. Works with `load.type: constant` (or omitted); rejected under `poisson` and `trace_replay`. |
| [`load.stages[].stop_condition`](./config.md#stop-conditions) (constant, poisson) | yes | no | A [condition](#conditions). |
| [`load.stages[].stop_condition`](./config.md#stop-conditions) (trace_session_replay) | yes | no | A [condition](#conditions) without `_over_sent` windows. |
| [`load.stages[].concurrency_level`](./config.md#concurrency-expressions) | yes | no | [Piecewise linear](#piecewise-linear-expressions), rounded (`floor`, `ceiling`, or whole-number steps), at least 1, bounded. |

A whole-number field also takes a bare number, which is a fixed value. A uniform over whole numbers
is `floor(Uniform(1, 4))`: 1, 2 and 3 each have the same weight, where `floor(Uniform(1, 3) + 1/2)`
gives the two ends half the weight of the middle.

## Legacy distribution blocks

Every numeric length, count, latency, and placement field above used to take a `{type, min, max, mean, std_dev}`
block. The block is deprecated: it still loads, rewritten to the expression it stood for, and the log
shows that expression so the config can be updated. The block's `min` and `max` become a `Min`/`Max`
clamp, `variance` becomes the `std_dev` it implies, and `total_count` is ignored because the number of
values to pre-generate comes from the load stages. On a whole-number field the result goes under
`floor(... + 1/2)`, the rounding the block applied, unless it is whole-numbered already like
`Min(Poisson(3), 10)`.

| Block | Expression |
| --- | --- |
| `{type: fixed, mean: 99.9}` | `99` (the truncated mean, as a bare number) |
| `{mean: 512, std_dev: 200, min: 10, max: 1024}` | `floor(Min(Max(Normal(512, 200), 10), 1024) + 1/2)` |
| `{type: uniform, min: 10, max: 100}` | `floor(Min(Uniform(10, 101), 100) + 1/2)`, or `floor(Uniform(10, 100) + 1/2)` on `data.input_distribution` and `data.output_distribution` under `synthetic`/`random` (dataset types rewrite any legacy filter block to `floor(Uniform(min, max))`, or `min` when `min == max`) |
| `{type: lognormal, mean: 150, std_dev: 60, min: 1, max: 4096}` | `floor(Min(Max(LogNormal(4.936, 0.385), 1), 4096) + 1/2)`, the underlying normal's parameters moment-matched to the block's mean and std_dev |
| `{type: poisson, mean: 3, min: 0, max: 10}` | `Min(Poisson(3), 10)` |
| `{type: skew_normal, mean: 200, std_dev: 80, skew: 2.5, min: 10, max: 2000}` | `floor(Min(Max(200 + 80*(0.928*Abs(Normal(0, 1)) + 0.371*Normal(0, 1)), 10), 2000) + 1/2)`, the Azzalini two-normal form |

Under `synthetic` and `random`, `data.input_distribution` and `data.output_distribution` compile with the parameterisations
their old sampler used, so a `uniform` there stays `floor(Uniform(min, max) + 1/2)` and a `lognormal` is shifted by
`min`. Under dataset types (`shareGPT`, `cnn_dailymail`, `billsum_conversations`, `infinity_instruct`), those fields are
token filter bounds only, so any legacy block compiles to `floor(Uniform(min, max))` (or `min` when `min == max`) to
preserve `[min, max]` filtering, including `min: 0` max-only filters. Same seed, same config gives the same draws run
after run; the draws differ from those the block produced before it was compiled this way.

`LogNormal(mu, sigma)` takes the underlying normal's parameters rather than the target lognormal's `mean` and `std_dev`. To convert a desired unclipped `(mean, std_dev)` into `(mu, sigma)`:

```text
sigma_sq = log(1 + (std_dev / mean)**2)
sigma    = sqrt(sigma_sq)
mu       = log(mean) - sigma_sq / 2
```

For `data.input_distribution` and `data.output_distribution`, the legacy sampler shifted by `min`, so substitute `mean - min` for `mean` above and add `min` back (`min + LogNormal(mu, sigma)`). For `skew_normal`, the Azzalini two-normal coefficients are `delta = skew / sqrt(1 + skew**2)` and `sqrt(1 - delta**2)`.

## Grammar

| Element | Examples | Notes |
| --- | --- | --- |
| Numbers | `512`, `0.25`, `1/300` | A bare YAML number and the same number as a string mean the same thing everywhere except `load.stages[].rate`, where a bare number keeps the jittered timer and a string sends at exact times. |
| Stage time | `t` | Seconds since the current stage started. Restarts at 0 in every stage. Only fields that vary over a stage allow it. |
| Arithmetic | `+ - * / **` | `2**(t/10)` is exponential growth. |
| Constants | `pi`, `E` | |
| Functions | `sin`, `exp`, `log`, `sqrt`, `Abs`, `Min`, `Max`, `Heaviside`, `Piecewise` | Any SymPy function. An unknown name is rejected. Conditions allow fewer (see [Conditions](#conditions)). |
| Random variables | `Normal(512, 128)`, `Poisson(64)` | See [Random variables](#random-variables). Only fields that allow randomness accept them. |
| Comparisons | `> >= < <=`, combined with `&` and `\|` | Conditions only. |

| Rejected expression | Why |
| --- | --- |
| `foo(3)` | `foo` is not a known function. |
| `x + 3` | `x` is not a known symbol. The only symbol is `t`. |
| `t >= 60` | A condition, not a number. Conditions go in fields that take one. |
| `1 +` | Does not parse. |

## Random variables

A random variable is one of the distributions in the table below. Any other distribution is rejected when the config loads, with an error that names it and lists these. Call one with constant arguments in the order shown: `Normal(512, 128)`.

| Distribution | Requires | Lowest | Highest | Whole numbers | Mean |
| --- | --- | --- | --- | --- | --- |
| `Normal(mean, std)` | `std > 0` | `-inf` | `inf` | no | `mean` |
| `LogNormal(mean, std)` | `std > 0` | `0` | `inf` | no | `exp(mean + std**2/2)` |
| `Exponential(rate)` | `rate > 0` | `0` | `inf` | no | `1/rate` |
| `Gamma(shape, scale)` | `shape > 0`, `scale > 0` | `0` | `inf` | no | `scale*shape` |
| `Uniform(left, right)` | `left < right` | `left` | `right` | no | `left/2 + right/2` |
| `Beta(alpha, beta)` | `alpha > 0`, `beta > 0` | `0` | `1` | no | `alpha/(alpha + beta)` |
| `Weibull(scale, shape)` | `scale > 0`, `shape > 0` | `0` | `inf` | no | `scale*gamma(1 + 1/shape)` |
| `Pareto(minimum, alpha)` | `minimum > 0`, `alpha > 0` | `minimum` | `inf` | no | `alpha*minimum/(alpha - 1)` when `alpha > 1`, otherwise infinite |
| `Poisson(mean)` | `mean > 0` | `0` | `inf` | yes | `mean` |
| `Binomial(n, p)` | `n >= 0`, `floor(n) == n`, `p >= 0`, `p <= 1` | `0` | `n` | yes | `n*p` |
| `Geometric(p)` | `p > 0`, `p <= 1` | `1` | `inf` | yes | `1/p` |
| `DiscreteUniform([values])` | at least one value, none repeated | `min(values)` | `max(values)` | when every value is | `mean(values)` |

Each row is everything the grammar knows about a distribution. `Requires` is checked when the config loads, so `Normal(512, 0)` is rejected there. `Lowest` and `Highest` are the smallest and largest value a draw can take. `DiscreteUniform` takes a list and picks each value equally often: `DiscreteUniform([128, 256, 512])`. The definitions are SymPy's, which do not always match the usual ones: check the parameter order here before porting a distribution from another tool. This table is generated from the code and compared against it by a test.

Worked examples, with arithmetic around a draw:

| Expression | Mean |
| --- | --- |
| `Normal(512, 128)` | 512 |
| `Uniform(64, 256)` | 160 |
| `LogNormal(6, 0.5)` | 457 |
| `Exponential(1/300)` | 300 |
| `Poisson(64)` | 64 |
| `Gamma(2, 100)` | 200 |
| `Beta(2, 5)` | 0.2857 |
| `Pareto(100, 3)` | 150 |
| `Weibull(300, 2)` | 265.9 |
| `128 + Poisson(64)` | 192 |
| `Min(LogNormal(6, 0.5), 4096)` | 457 |
| `Normal(512, 128) + Normal(0, 16)` | 512 |

What the parameters mean where it is easy to get wrong:

- `LogNormal(mean, std)`: the mean and standard deviation of the underlying normal, not of the result. `LogNormal(6, 0.5)` has a mean near `exp(6 + 0.5**2/2)`, about 457.
- `Exponential(rate)`: a rate, so the mean is `1/rate`. Use `Exponential(1/300)` for a mean of 300.
- `Weibull(scale, shape)`: scale first.
- `Pareto(minimum, alpha)`: never below `minimum`. The mean is infinite when `alpha` is 1 or less.
- `Geometric(p)`: the number of tries up to and including the first success, so the lowest draw is 1.

Each occurrence of a constructor is an independent draw, so `Normal(0, 1) + Normal(0, 1)` adds two separate samples.

| Rejected expression | Why |
| --- | --- |
| `Rayleigh(2)` | `Rayleigh` has no row in the table. |
| `Normal(512, 0)` | `std` must be greater than 0. |
| `Uniform(256, 64)` | `left` must be less than `right`. |
| `Normal(t, 128)` | An argument must be a constant. |
| `Normal(512)` | `Normal` takes two arguments. |

## Conditions

A condition is a comparison over `t`, used where a field waits for something to become true. It must be false at `t = 0` and then true from some time onward, and this is proved when the config loads, so a condition reduces to the exact time it becomes true. A condition can also read what the stage measures, see [Measured terms](#measured-terms).

| Condition | Holds from (s) |
| --- | --- |
| `t >= 60` | 60 |
| `t > 90.5` | 90.5 |
| `t >= 2*60` | 120 |
| `(t >= 300) \| (t >= 60)` | 60 |
| `(t >= 300) & (t >= 60)` | 300 |
| `60 < t` | 60 |
| `sqrt(t) >= 8` | 64 |
| `t**2 >= 3600` | 60 |
| `exp(t/10) > 100` | 46.05 |

A condition may use `+ * /`, powers, `sqrt`, `exp`, `log`, `Min`, `Max`, the four inequalities, `&` and `|`. Other functions are rejected because SymPy's solver gives wrong answers for some of them (`Abs` among them). `&` and `|` bind tighter than a comparison, so parenthesise each comparison.

| Rejected condition | Why |
| --- | --- |
| `t = 60` | Equality holds at a single instant, which a check can step over. |
| `t == 60` | Same. |
| `t < 60` | True at the start, then false. It must become true and stay true. |
| `(t >= 60) & (t < 120)` | Only true between 60 and 120. |
| `t >= 0` | Already true at `t = 0`. |
| `sin(t) > 0` | `sin` is not allowed in a condition. |
| `Abs(t - 30) > 10` | `Abs` is not allowed in a condition. |
| `t >= 60 & t < 120` | `&` binds tighter than `>=`; parenthesise each comparison. |
| `t` | A number, not a condition. |
| `Normal(0, 1) >= t` | Random. A condition must be the same on every run. |
| `requests >= 1000` | `requests` is not a known symbol. |

An error names the comparison or name at fault and, when the condition has more than one clause joined by `|`, the clause it sits in: `Cause: 't < 120' in clause 37 of 50, '((t >= 60) & (t < 120))'`. It quotes at most the first 80 characters of the condition, so the message is the same size for one clause or fifty.

## Measured terms

A condition can read what the stage measures, so it can become true on a latency or error threshold as well as on time. A measured term is a window function over finished requests, written in PromQL's range syntax: `quantile_over_time(0.99, ttft[30s])` is the p99 time to first token of the requests that finished in the last 30 seconds. Terms are evaluated in-process on every finished request, by the report's own formulas, so a quantile is the exact quantile of those requests rather than a histogram estimate and each value is the one the report writes.

> **Series names are short, not the report's field names.** A condition says `ttft` where the report says `time_to_first_token`, and `latency` where it says `request_latency`. Writing the report's name is rejected with the short name in the error. The table below is the full list. It is checked against the code in both directions, so a series cannot be added, renamed or dropped without this table changing too.

| Series | Report field | Unit | Samples | Labels | Runtime metric |
| --- | --- | --- | --- | --- | --- |
| `latency` | `request_latency` | s | Every successful request: end minus start. | none | `inference_perf_request_latency_seconds` |
| `ttft` | `time_to_first_token` | s | Successful streamed requests. | none | `inference_perf_time_to_first_token_seconds` |
| `tpot` | `time_per_output_token` | s | Successful streamed requests with more than one output token. | none | `inference_perf_time_per_output_token_seconds` |
| `ntpot` | `normalized_time_per_output_token` | s | Successful requests with output tokens. | none | `inference_perf_normalized_time_per_output_token_seconds` |
| `schedule_delay` | `schedule_delay` | s | Every request: how late it was sent against its schedule. | none | `inference_perf_schedule_delay_seconds` |
| `error` | none | 0 or 1 | Every request that was answered: 1 if it failed. A cancelled request has no sample. | none | `inference_perf_requests_total` |
| `prompt_tokens` | none | tokens | Every successful request: tokens in its prompt. | none | `inference_perf_prompt_tokens_total` |
| `output_tokens` | none | tokens | Every successful request: output tokens, by the report's count. | none | `inference_perf_output_tokens_total` |

There is no inter-token latency series. The report re-derives each token's timestamp from the raw response chunks when it writes the report, so a value measured during the run would be a different number under the same name.

A window function is `<aggregate>_over_<window>(...)`, and any aggregate works with any window. Like the series table, the two tables below are checked against the code in both directions.

| Aggregate | Reads |
| --- | --- |
| `avg` | Mean of the samples. |
| `min` | Smallest sample. |
| `max` | Largest sample. |
| `sum` | Sum of the samples. |
| `count` | Number of samples. |
| `stddev` | Population standard deviation, as PromQL computes it. |
| `quantile` | The q-quantile, with q first and between 0 and 1, interpolated linearly as PromQL does. |

There is no median: use `quantile(0.5, ...)`.

| Window | Selects |
| --- | --- |
| `_over_time` | PromQL's window: samples that finished inside a range such as ttft[30s], with optional offset and @. |
| `_over_last` | Ours: the last n samples, written (series, n). |
| `_over_sent` | Ours: requests a up to b in the order they were sent, counting from 0, written (series, a, b). |

| Window function | Reads |
| --- | --- |
| `quantile_over_time(0.99, ttft[30s])` | p99 TTFT of requests that finished in the last 30 s. |
| `avg_over_time(latency[10s] offset 10s)` | Mean latency of requests that finished in the 10 s before the last 10 s. |
| `sum_over_time(error[60s] @ 120)` | Failures that finished between stage seconds 60 and 120. |
| `avg_over_last(latency, 100)` | Mean latency of the last 100 successful requests. |
| `quantile_over_last(0.9, ttft, 50)` | p90 TTFT of the last 50 streamed requests. |
| `avg_over_sent(ttft, 10, 30)` | Mean TTFT of the 11th to 30th request sent. |

A range is a PromQL duration: `500ms`, `30s`, `5m`, `1h`, `1m30s`. `offset` moves the range back. `@` ends the range at a stage second, the same clock as `t`. That differs from PromQL, where `@` takes a unix timestamp. Subqueries (`[30s:5s]`) are not supported.

A term has no value until its window is complete, and a comparison on a term with no value is false, so the rest of the condition decides. A time range is complete once it lies inside the stage, so `ttft[30s]` has no value before `t = 30`. `_over_last(series, n)` needs `n` samples. `_over_sent(series, a, b)` needs every request from `a` up to `b` to finish, and a failed request counts as finished even though it has no latency. A window with no samples has no value either.

A condition can also read these signals directly, with no window.

| Signal | Reads | Labels | Runtime metric |
| --- | --- | --- | --- |
| `completed` | Requests finished so far in the stage: successes, failures and cancellations. | `status` | `inference_perf_requests_total` |
| `errors` | Failed requests so far in the stage. A cancelled request is not a failure. | none | `inference_perf_requests_total` |
| `in_flight` | Requests sent and not yet finished. | `phase` | `inference_perf_requests_in_flight` |
| `queued` | Requests due by their schedule and not yet sent. Above 0 the load generator is behind. | none | `inference_perf_requests_queued` |
| `since_last_completion` | Seconds since a request last finished, or since the stage started if none has. | none | `inference_perf_last_completion_timestamp_seconds` |

**A signal can be read by label, in PromQL's selector syntax.** The Labels column above names the labels a condition can select by, and this table their values. A label is a value from a fixed set that the signal's runtime metric carries. Ids and free text, such as a session id or an error message, are never labels. A signal read without a selector is the total over every value. Only `=` is supported.

| Signal | Label | Values |
| --- | --- | --- |
| `completed` | `status` | `success`, `failure`, `cancelled` |
| `in_flight` | `phase` | `waiting`, `streaming` |

A request in flight is `waiting` until its first token arrives and `streaming` after. A request that is not streamed stays `waiting` until it finishes. `queued` is 0 where there is no send schedule to be behind: `concurrent` and `trace_session_replay` stages, and `num_workers: 0`.

**A count can be read as it was earlier, with `offset`.** `completed offset 60s` is the number of requests that had finished 60 seconds ago. It has no value before `t = 60`. `offset` applies to `completed` and `errors`. The other signals are not counts.

| Signal read | Reads |
| --- | --- |
| `completed{status="failure"}` | Failed requests so far, the same number as `errors`. |
| `completed{status="cancelled"}` | Requests cancelled at stage teardown so far. |
| `completed offset 60s` | Requests that had finished 60 s ago. |
| `completed{status="success"} offset 1m30s` | Successful requests that had finished 90 s ago. |
| `errors offset 30s` | Failed requests that had finished 30 s ago. |
| `in_flight{phase="waiting"}` | Requests sent that have no token yet. |
| `in_flight{phase="streaming"}` | Requests that have received their first token and not finished. |

A measured term is the system under test, so it cannot be solved like `t`. The time part of the condition is still proved when the config loads, twice. With every measured comparison false the condition must still become true on time alone: that is the time it holds by. With every measured comparison true it must again become true from some time onward: that is the earliest a measured term can make it hold. So a measured term can only make a condition hold sooner, never keep it from holding.

| Condition | Holds by (s) | Can hold from (s) |
| --- | --- | --- |
| `(t >= 600) \| (quantile_over_time(0.99, ttft[30s]) > 2)` | 600 | 0 |
| `((t >= 60) & (avg_over_last(latency, 100) > 1)) \| (t >= 600)` | 600 | 60 |
| `(t >= 300) \| (errors >= 10)` | 300 | 0 |
| `(t >= 300) \| (completed{status="failure"} >= 10)` | 300 | 0 |
| `(t >= 600) \| ((completed{status="success"} offset 60s) >= 200)` | 600 | 0 |
| `(t >= 600) \| (queued > 50)` | 600 | 0 |
| `(t >= 600) \| ((in_flight{phase="waiting"} > 0) & (since_last_completion > 30))` | 600 | 0 |
| `(t >= 300) \| (avg_over_last(error, 100) > 0.05)` | 300 | 0 |
| `(t >= 900) \| (avg_over_time(latency[10s]) > 1.5*avg_over_time(latency[10s] offset 10s))` | 900 | 0 |
| `(t >= 900) \| (avg_over_last(ttft, 20) > 2*avg_over_sent(ttft, 10, 30))` | 900 | 0 |
| `(t >= 600) \| ((in_flight > 0) & (since_last_completion > 30))` | 600 | 0 |

| Rejected condition | Why |
| --- | --- |
| `quantile_over_time(0.99, ttft[30s]) > 2` | Never holds on time alone. Write `(t >= 600) \| (...)`. |
| `(t >= 60) & (avg_over_last(ttft, 50) > 2)` | Same: with the term false it never becomes true. |
| `(t >= 600) \| ((t < 300) & (errors > 10))` | With the term true it holds until 300, then lapses until 600. Each part must hold from some time onward. |
| `(t >= 600) \| (ttft > 2)` | A series is not a value. Read it through a window function, such as `avg_over_last(ttft, 100)`. |
| `(t >= 600) \| (avg_over_time(time_to_first_token[30s]) > 2)` | The report's field name. The series is `ttft`. |
| `(t >= 600) \| (median_over_time(ttft[30s]) > 2)` | No median. Use `quantile_over_time(0.5, ttft[30s])`. |
| `(t >= 600) \| (avg_over_time(ttft[30s:5s]) > 2)` | Subqueries are not supported. |
| `(t >= 600) \| (avg_over_time(ttft[10s] @ start()) > 2)` | `@` takes a stage second. |
| `(t >= 600) \| (completed{status="sucess"} >= 10)` | `status` is one of `success`, `failure`, `cancelled`. |
| `(t >= 600) \| (completed{session="a1"} >= 10)` | `session` is an id, not a label. `completed` takes `status`. |
| `(t >= 600) \| (completed{status!="success"} >= 10)` | Only `=` is supported in a selector. |
| `(t >= 600) \| (errors{status="failure"} >= 10)` | `errors` takes no labels. |
| `(t >= 600) \| (in_flight{phase="queued"} > 50)` | `queued` is a signal of its own. `phase` is `waiting` or `streaming`. |
| `(t >= 600) \| (in_flight offset 30s > 100)` | `offset` applies to the counts `completed` and `errors`. |
| `(t >= 600) \| (latency{status="success"} > 2)` | A series takes no selector. Read it through a window function. |
| `(t >= 600) or (avg_over_last(ttft, 50) > 2)` | Combine comparisons with `\|` and `&`, not `or` and `and`. |

## Piecewise-linear expressions

Some fields hold a set point that the load generator changes at exact times, such as a concurrency level. They accept only piecewise-linear expressions: a straight line in `t` between breakpoints. The expression is split into its lines when the config loads, so every breakpoint, and every time the value crosses a threshold, is exact.

Allowed: numbers, `t`, `+ -`, multiplying or dividing by a constant, `Min`, `Max`, `Abs`, `Heaviside`, and `Piecewise` whose conditions compare lines in `t`. A product of two terms in `t` is allowed where one of them is constant, so `t*Heaviside(t - 30)` (0, then `t`) is fine. Functions of constants are fine anywhere: `sqrt(2)*t` is a line.

| Piecewise-linear expression | Breakpoints |
| --- | --- |
| `12` | 0 |
| `Min(1 + t/6, 64)` | 0, 378 |
| `Piecewise((8, t < 60), (32, True))` | 0, 60 |
| `Max(1, Min(t/2, 120 - t/2))` | 0, 2, 120, 238 |
| `4 * (1 + Heaviside(t - 30) + Heaviside(t - 60))` | 0, 30, 60 |
| `64 - Abs(t - 60)` | 0, 60 |
| `t*Heaviside(t - 30)` | 0, 30 |

At a breakpoint the new line applies. What an expression does at the single instant of a jump (`Heaviside(0)` is 1/2) is ignored.

| Rejected piecewise-linear expression | Why |
| --- | --- |
| `t**2` | A power of `t` bends the line. |
| `1/t` | So does dividing by `t`. |
| `sin(t)` | `sin` is not allowed on `t`. |
| `t*Min(t, 5)` | `t` times `t` before `t = 5`. |
| `Normal(10, 2)` | Random. A set point must be the same on every run. |
| `Piecewise((8, t < 60))` | No value from `t = 60` on. End with a `True` branch. |

## Value ranges

A field can restrict the values an expression may take, for example a rate must not be negative. A value that can provably fall outside the range is rejected when the config loads; one that can only be caught while sampling raises then. Fields that would rather truncate random draws say so in their own docs.

Some fields need an expression's largest possible value, for example to check that a request fits the model's context. That bound is worked out from the expression: each random variable contributes its support, and `Min`, `Max`, `Abs`, `floor`, `ceiling` and arithmetic combine them. The bound can be wider than the true range but never narrower. An expression with no finite upper bound, such as a bare `Normal(50, 10)`, can be capped with `Min(...)`.

| Expression | Lower | Upper |
| --- | --- | --- |
| `Uniform(64, 256)` | 64 | 256 |
| `Min(LogNormal(6, 0.5), 4096)` | 0 | 4096 |
| `Min(2*Uniform(10, 20), 30)` | 20 | 30 |
| `128 + Poisson(64)` | 128 | inf |
| `Normal(50, 10)` | -inf | inf |
| `Min(Normal(50, 10), 99)` | -inf | 99 |
| `Beta(2, 5)` | 0 | 1 |
| `Abs(Normal(0, 1))` | 0 | inf |

## Whole numbers

A token length or a count takes an expression only when every value it can take is provably a whole number. Nothing is rounded for you. A discrete distribution such as `Poisson` or `Binomial` is whole-numbered already. Wrap a continuous one in `floor(...)` to round down, `ceiling(...)` to round up, or `floor(... + 1/2)` to round to the nearest. Bounds pass through the wrapper, so `floor(Min(Normal(50, 10), 99))` is at most 99.

Each field also has a range, stated in its description and in [cli_flags.md](./cli_flags.md): a token length is at least 1 (except `system_prompt_len` and `dynamic_system_prompt_len`, which allow 0), a count or a duration at least 0, and `insertion_point` within [0, 1]. The expression's bounds must prove it stays in range when the config loads, so an unbounded `floor(Normal(50, 10))` on a token length is rejected with the form that fits, `Max(floor(Normal(50, 10)), 1)`. An expression whose bounds can't be proven, such as a `Piecewise` mixture, is rejected the same way.

| Whole-number expression | Lower | Upper |
| --- | --- | --- |
| `Poisson(2)` | 0 | inf |
| `Min(Poisson(30), 57)` | 0 | 57 |
| `128 + Binomial(64, 1/2)` | 128 | 192 |
| `floor(Uniform(64, 256))` | 64 | 256 |
| `floor(Min(LogNormal(6, 0.5), 4096) + 1/2)` | 0 | 4096 |
| `floor(Min(Max(Normal(5, 3), 1/2), 20) + 1/2)` | 1 | 20 |
| `ceiling(Uniform(0, 2))` | 0 | 2 |

| Rejected whole-number expression | Why |
| --- | --- |
| `Normal(512, 128)` | Continuous. Write `floor(Normal(512, 128))`. |
| `Poisson(4) / 2` | Can be 1.5. |
| `Min(Poisson(30), 57.5)` | The cap is not a whole number. |
| `Poisson(2) + Uniform(0, 1)` | A continuous term inside the sum. |
