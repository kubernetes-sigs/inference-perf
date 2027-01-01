# Interactive Chat Workload

This workload simulates a multi-turn chat conversation between a user and an AI assistant.

## 1. Use Case and Distributions
**What it is**: Standard conversational AI interaction, where users ask questions and get answers in a multi-turn session.
**Why the distributions**:
- **Input Sequence Length (ISL)**: Log-Normal. Most sessions start with short prompts, but a long tail exists for power users or copy-pasted context.
- **Output Sequence Length (OSL)**: Normal. Standard conversational lengths are relatively consistent.
- **Number of Turns**: Log-Normal. Most users ask 1-3 questions, some maintain long threads.
- **Time between turns**: After a reply, `conversation_replay` uses `tool_call_latency_sec` to simulate the time a person takes to read and respond.

### Choosing a pause profile

The default [inference-perf.yaml](inference-perf.yaml) matches `config.json`. Its median pause is about 34 seconds. Run the optional profile from the repository root to test cache retention over longer pauses.

```sh
inference-perf --config_file workload-catalog/interactive-chat/inference-perf-long-pauses.yaml
```

Only the pause distribution changes. The lognormal mean and standard deviation below apply before clipping.

| Profile | Mean (s) | Standard deviation (s) | Bounds (s) | Median (s) | Pauses over 5 min |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 45 | 40 | 5–300 | 34 | 0% |
| Long pauses | 300 | 900 | 1–1,200 | 95 | 22% |

The long-pause profile approximates the 96 s and 93 s medians reported for Bailian and WildChat in [#1349](https://github.com/kubernetes-sigs/inference-perf/issues/1349). Clipping at 20 minutes bounds each individual pause, including the last one in a stage.

Each pause occupies a concurrency slot. The mean pause after clipping is about 225 s, so budget several hours for the five 300-request stages. The first stage alone can take about two hours at concurrency 10.

The 22% in the table refers to sampled pauses. At higher concurrency, a stage can send all 300 requests before many long pauses end, reducing the share of follow-ups that arrive more than five minutes after the previous reply. Check this share when comparing cache reuse across stages.

Longer pauses give the server more time to evict a prefix but also reduce the request rate. Compare the achieved request rate alongside cache reuse. To match a target rate, tune `concurrency_level` and keep `num_conversations` at least as high as the largest concurrency level.

## 2. Reference Datasets
- **[Qwen Bailian Usage Traces](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon)**: Anonymous real-world usage traces from the Qwen Bailian platform, reflecting actual user chat behavior and distributions.


## 3. System Impact
- **High Concurrency**: Requires handling many simultaneous users with low latency expectations.
- **KV Cache Growth**: KV cache grows with each turn, putting pressure on memory over time if not managed (e.g., via prefix caching).
- **Latency Sensitivity**: Time-to-first-token (TTFT) and inter-token latency (ITL) are critical for user experience.
