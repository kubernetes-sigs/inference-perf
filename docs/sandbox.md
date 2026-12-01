# Sandbox: replaying tool calls on GKE Agent Substrate

During TraceLab session replay, the gap between two LLM calls is either tool
execution or user idle time. By default inference-perf sleeps through it. With a
top-level `sandbox` config, the gap runs on a **sandbox actor** instead
([GKE Agent Substrate](https://github.com/agent-substrate/substrate)), so the
benchmark also measures what the sandbox adds to an agent session: actor wake,
suspend, and tool dispatch through the router.

`server` is the LLM under test; `sandbox` is the tool-execution side under test.
inference-perf acts as the agent harness: LLM calls go to the model server as
usual, and each recorded tool call runs in the session's actor.

> [!NOTE]
> The sandbox is supported with `tracelab_trace_replay` only. TraceLab records
> every tool call with its own timestamps and which input triggered each round;
> other traces (Weka, OTel without tool spans) only record one undifferentiated
> gap. Configuring `sandbox` with another `data.type` is rejected at startup.

## What happens in a session

The replay stays closed-loop: each LLM call is sent after its predecessor
completes plus the recorded gap. Token counts, prefix reuse and gaps come from
the trace; LLM latency is measured live.

1. **Session start**: create an actor from the ActorTemplate and wake it (cold:
   restore from the template's golden snapshot). This starts turn 0.
2. **LLM call**: as in plain TraceLab replay.
3. **Gap before the next round**, classified from the trace:

   | The next round was triggered by | Gap | What the sandbox does |
   |---|---|---|
   | `tool_result` (last input event) | tool | Wake the actor if suspended, then run each tool the previous round emitted, concurrently, at its recorded offset |
   | `user_message` (last input event) | idle | Suspend the actor (`actor.suspend.between_turns`), wait out the recorded idle time, wake it. Starts the next turn |
   | `tool_result` of a tool that waits for a person, and no other tool | idle | As for `user_message`: the answer is the user's next input |
   | no input events, previous round emitted tools | tool | As for `tool_result` |
   | no input events, no tools | none | Plain wait (the recorded gap is zero) |

   Tools that wait for a person are Claude Code's `AskUserQuestion` (a question)
   and `ExitPlanMode` (plan approval), and Codex's `request_user_input`. They are
   never executed in the actor: a gap that waits only on them is idle, and in a
   tool gap that also runs other tools only the other tools run.

4. **Session end**: delete the actor (`actor.delete_on_session_end`).

### Replaying each tool call

A tool gap starts when the previous LLM call ends (`prev_end`: the round's last
model-output event). Tools only run after the LLM call has finished, so each tool
covers the part of its recorded window that falls after that point:

- start `max(emitted_at − prev_end, 0)`, end `result_at − prev_end`
- executed in the actor as `sleep <end − start>`
- a tool that finished while the response was still being generated runs
  `sleep 0` (one router round trip)

Every tool result therefore lands when the trace recorded it, and the gap keeps
its recorded length. After the tools finish, any remainder of the recorded gap is
waited out client-side. Tools without timestamps start at the gap start and run
for their recorded latency.

`tool_wall_latency_ms` is measured from the moment the tool call appears in the
response (`result_at − emitted_at`), so the trace cannot tell whether a tool
started while the response was streaming or only after it. Replaying from
`prev_end` keeps the gap faithful either way; it does not model actor occupancy
during the LLM output.

### Actors

- Each session runs all its gaps on one actor, created at session start and
  deleted when the session ends.
- `actor.suspend.between_turns` (default on) suspends the actor while the user is
  idle; the next turn wakes it before its first LLM call.
- `actor.suspend.snapshot_durability` picks Substrate's `DurabilityMode`: `async`
  returns once the snapshot is on the node, `sync` once it is in durable storage.
- A suspended actor is always woken by inference-perf calling `ResumeActor`.

### Suspending while LLM calls run

The agent loop (inference-perf) runs outside the actor, so the actor is not
needed while an LLM call runs. `actor.suspend.during_llm` suspends it then:

| `mode` | Suspends during |
|---|---|
| `never` (default) | no LLM call: the actor stays up for the whole turn |
| `always` | every LLM call |
| `predicted` | LLM calls predicted to last longer than `min_llm_sec` (default 0.5 s, about one suspend plus one resume) |

- The prediction is the call's recorded duration (last input event to last
  model-output event of the round). `prediction_error` scales it by a random
  factor in [1 − e, 1 + e] to study imperfect predictions.
- The suspend runs in the background while the call streams. With any mode but
  `never` the actor is no longer woken when a turn starts; its first tools wake it.
- `prewarm` (default on) starts the resume `prewarm_lead_sec` (default 0.2 s)
  before the predicted end of a call whose response leads to tools, so the actor
  is up when they arrive. A call that ends before the prewarm began cancels it,
  and its tools wake the actor. Without prewarm every such tool gap waits for a
  resume.
- `send_recorded_llm_timing` sends each call's recorded duration, time to first
  token and prompt size as request headers (`X-Replay-Duration-Ms`,
  `X-Replay-Ttft-Ms`, `X-Replay-Prompt-Tokens`), for a fake model server that
  answers in the recorded time; the prediction is then exact.

## Metrics

Three report files gain sandbox fields; runs without `sandbox` are unchanged.

**`per_request_lifecycle_metrics.json`**: `info.agent_gap` describes the gap
before the request:

```json
"agent_gap": {
  "turn_index": 0, "gap_kind": "tool", "executor": "substrate",
  "trace_wait_sec": 1.55, "gap_start": 812.31, "gap_end": 813.89,
  "actor": "ip-3f2a1c-6b0e…", "actor_create_sec": null, "suspend_sec": null,
  "actor_ready_start": 812.31, "actor_ready_sec": null, "cold": null,
  "tools": [
    {"name": "Read", "start_sec": 0.0, "duration_sec": 0.0,  "tool_exec_sec": 0.026, "tool_exec_overhead_sec": 0.026, "exit_code": 0, "error": null},
    {"name": "Bash", "start_sec": 0.0, "duration_sec": 1.55, "tool_exec_sec": 1.578, "tool_exec_overhead_sec": 0.028, "exit_code": 0, "error": null}
  ],
  "error": null
}
```

- `actor_ready_sec`: from the moment the gap needs the actor until it serves,
  including waiting out a background suspend or a prewarm still in flight. `null`
  when the actor was already running.
- `resume_sec`: the ResumeActor call alone, when the gap resumed the actor.
- `prewarmed` / `early_wake_sec`: the tools found the actor up from a prewarm, and
  how long it had been up before they needed it (live time spent waiting).
- `actor_transitions`: actor state changes during the gap (`running: true` when a
  resume began, `false` when a suspend finished); `tools[].exec_start` is when
  each execution was sent.

With `during_llm`, `info.agent_llm` describes the request's LLM call:
`predicted_sec` / `actual_sec`, `suspend_requested`, the suspend
(`suspend_start`, `suspend_sec`), the prewarm (`prewarm_start`, `prewarm_sec`,
`prewarm_cold`) and its `actor_transitions`.
- `tool_exec_overhead_sec` = `tool_exec_sec − duration_sec`: router and sandbox
  overhead per tool call.

**`per_session_lifecycle_metrics.json`**: per session, `agent_turns` (one entry
per turn: `turn_index`, `cold`, `turn_latency_sec`, `success`, and
`actor_live_sec` (actor running within the turn), `tool_busy_sec` (union of the
turn's tool executions), `exposed_wake_sec` (time the turn waited for the actor
to wake)) and `sandbox` (counts and simple aggregates: actors, create time, wakes
and their cold / warm latency, suspends, tool calls and their overhead, tool
errors, and the session's `actor_live_sec`, `tool_busy_sec`,
`live_to_tool_ratio`, `num_llm_suspends`, `num_prewarms`, `num_prewarm_hits`).

Actor live time comes from the recorded state changes: running from the start of
a resume to the end of the next suspend, and until the session's last request
when it is never suspended again.

`turn_latency_sec` runs from the moment the turn needs the actor (session start,
or the end of the user's idle time) to the end of the turn's last LLM call.

**`summary_session_lifecycle_metrics.json`**: `agent_session`, over all turns of
all sessions:

| Field | Definition |
|---|---|
| `turn_latency_sec` | `all` / `cold` (first turn of each session) / `warm` |
| `sandbox.actor_ready_sec` | Wake latency, `all` / `cold` / `warm` |
| `sandbox.suspend_sec` | SuspendActor latency |
| `sandbox.actor_create_sec` | CreateActor latency |
| `sandbox.tool_exec_overhead_sec` | Router + sandbox overhead per tool call |
| `sandbox.tool_error_rate` | Tool calls that errored or exited non-zero |
| `sandbox.turn_live_to_tool_ratio` | Per turn with tools: actor live time / tool busy time |
| `sandbox.live_to_tool_ratio` | The same over all turns: Σ live / Σ tool busy |
| `sandbox.turn_exposed_wake_sec` | Per turn: time spent waiting for the actor to wake |
| `sandbox.prewarm_hit_rate` | Tool gaps that found the actor prewarmed and waited for nothing, among those that found it down or prewarmed |

Turns are pooled, so sessions with many turns weigh more; cold samples number
one per session.

## Configuration

```yaml
sandbox:
  type: substrate                  # substrate | fake_substrate
  actor:                           # backend-independent actor behavior
    name_prefix: ip
    suspend:
      between_turns: true
      during_llm:
        mode: never                # never | always | predicted
        min_llm_sec: 0.5           # predicted: only calls predicted to last longer
        prewarm: true              # resume before the predicted end of the call
        prewarm_lead_sec: 0.2
        prediction_error: 0.0
      snapshot_durability: async   # async | sync
    tool_call:
      timeout_sec: 3600            # one request per tool: longer than the longest tool
    delete_on_session_end: true
  substrate:                       # Substrate specifics (type: substrate)
    atespace: ip-bench
    actor_template: python-runtime
    api:
      endpoint: api.ate-system.svc:443
      server_name: api.ate-system.svc
      ca_path: /run/ate/ca.crt
      cert_bundle_path: /run/ate/credential-bundle.pem   # or token_path
    router:
      url: https://atenet-router.ate-system.svc
      execute_path: /execute
      ca_path: /run/ate/ca.crt
      cert_bundle_path: /run/ate/credential-bundle.pem
    request_timeout_sec: 120

data:
  type: tracelab_trace_replay
  tracelab_trace_replay:
    trace_files: [/data/tracelab.jsonl]
    filter: "lambda x: x['max_tokens'] < 262144"   # skip sessions that do not fit the model
    trace_idle_gap_cap_seconds: null               # replay every gap as recorded
    predecessor_wait_timeout_sec: 86400            # uncapped sessions can run past the 1h default
```

With uncapped gaps a session can run for hours; raise
`predecessor_wait_timeout_sec` (default 3600s), or events still waiting on a
predecessor after an hour fail the session.

Each tool is one `/execute` request held open for the tool's whole replayed
duration, as a harness runs a long command. TraceLab tools run up to ~10
minutes, past three 5-minute defaults that must all be raised above the
longest tool:

| Limit | Default | On expiry | Raise with |
|---|---|---|---|
| atenet-router (Envoy) route timeout | 5 min | HTTP 504 `upstream request timeout` | router flag `--route-timeout`, e.g. `kubectl -n ate-system patch deployment atenet-router --type json -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--route-timeout=1h"}]'` |
| agent-sandbox runtime command timeout | 300 s | process killed, `exit_code: 1` | `SANDBOX_EXEC_TIMEOUT_SECONDS` env on the ActorTemplate's container |
| inference-perf client timeout | 3600 s | tool error | `sandbox.actor.tool_call.timeout_sec` |

`type: fake_substrate` runs the same lifecycle against an in-process stand-in
whose latencies come from `sandbox.fake` (create, cold / warm resume, snapshot
capture, snapshot upload, exec overhead, jitter); defaults are rounded from a
real Substrate run. An `async` suspend waits for the capture only, a `sync` one
for the upload too. The fake has no nodes, so durability shows up as latency
only. With every latency at zero it is an "ideal sandbox" baseline to compare a
real run against.

## Running against a real Substrate install

Run inference-perf as a Job in the cluster with the Helm chart; the values a
sandbox run needs (pod certificate, Substrate CA, trace ConfigMap) are in
[deploy/inference-perf](../deploy/inference-perf/README.md#sandbox-gke-agent-substrate).

The backend talks to ateapi over gRPC (`substrate.ateapi.v1.Control`) and to
actors through `atenet-router`, so inference-perf runs as a Pod in the cluster:

1. Label the benchmark namespace `ate.dev/api-access=true` (ate-system's NetworkPolicies admit API clients only from labeled namespaces).
2. Authenticate to ateapi with a projected ServiceAccount token (audience `api.ate-system.svc`, `substrate.api.token_path`) or a pod certificate (`substrate.api.cert_bundle_path`); verify it with the `servicedns.podcert.ate.dev/identity` ClusterTrustBundle (`substrate.api.ca_path`).
3. `atenet-router` accepts mTLS only: project a pod certificate (`substrate.router.cert_bundle_path`) and add the Pod's SPIFFE ID to the router's `--ingress-allowed-spiffe-ids`.
4. Create an ActorTemplate whose container serves the agent-sandbox runtime API (`POST /execute {"command": ...}` → `{stdout, stderr, exit_code}`) on the actor's **default ingress port (80)**, plus a WorkerPool sized for the concurrency you replay.

## Limitations

- Tools are replayed as `sleep`: no CPU or I/O load, so real command cost under gVisor and node contention are not measured.
- The recorded tool latency already includes the original machine's dispatch overhead; the sandbox overhead is added on top, so turn latency is an upper bound.
- Tool latency may include human approval time (permission prompts), which the trace does not separate. Only the tools that exist to ask the user (see the gap table) are told apart.
- Tools start only after the LLM call ends (see above).
- The LLM call does not traverse the actor's egress gateway (inference-perf is the harness, outside the actor).
- `grpcio` and `protobuf` must be importable for `type: substrate` (install the `sandbox` extra: `pdm install -G sandbox`, or build the image with `--build-arg PDM_GROUPS=sandbox`).
