# Stack Record prototype (`stack-record-proto`)

Standalone, zero-ML-dependency prototype of the Kubernetes Stack Record. It depends only on
`pydantic` and `pyyaml`, and it is independent from `inference-perf` v1.0.

## What the record is

A stack record states what a Kubernetes cluster looked like when a benchmark ran, using
only types that already exist upstream. The record defines no vocabulary of its own: no
enums, no normalized hardware names, no engine or parallelism summary, no verdict about the
run.

```
kind, version, run, producer, derived_from     llmd-benchmark-report Artifact envelope
stack_hash                                     sha256 over the first observation
anonymized                                     whether the scrub policy was applied to the content
scrub_policy {version, digest}                 the policy data file that defines the hash and the published content
targets[]                                      core/v1 ObjectReference
observations[]
  time
  server_version                               version.Info from GET /version
  events[] {type, object}                      meta/v1 WatchEvent wrapping a native API object
  reads[] {resourceAttributes | nonResourceAttributes, status}
                                               authorization.k8s.io/v1 attributes plus meta/v1 Status
out_of_band[] {target, request {method, path}, response}
                                               verbatim responses from non-Kubernetes APIs
```

Anything a user configured appears once, verbatim, where they set it. vLLM
`--tensor-parallel-size=4` is the string `--tensor-parallel-size=4` in
`spec.containers[].args`. A value the user did not set appears nowhere.

## What is read

The reader asks the API server which resource types it serves (API discovery) and lists
every listable namespaced type in the requested namespaces. No list of resource types in
the collector decides what a record can contain, so a custom resource that ships next year
is read without a code change.

Three things are handled by name, each for a stated reason:

| Type | Handling | Reason |
| :--- | :--- | :--- |
| core/v1 `Secret` | Never requested. The transport also refuses any path containing `/secrets`. | Hard privacy rule. |
| `coordination.k8s.io` `Lease` | Never requested. | A heartbeat: its `spec` is rewritten every few seconds and names its holder in free text. Recording it would report a change at every observation and make the stack hash unstable. |
| `Event` | Listed separately. | The same objects are served under two API groups, and an Event belongs to a record when it regards a recorded object. |

Cluster scope is not listed by discovery. Nodes and the class types in
`OPTIONAL_CLUSTER_RESOURCES` are listed, plus controller workloads in the public system
namespaces. On the cluster measured for this decision, listing every cluster-scoped type
would read 9.2 MB per observation (8.3 MB of it CustomResourceDefinitions) and every
ClusterRoleBinding and Namespace of every other tenant.

All requests go through one `kubectl proxy` on a private unix socket (GET only). Measured on
a GKE 1.36 cluster, one serving namespace, median of repeated reads:

| | One `kubectl` per type, fixed lists | One connection, discovery |
| :--- | ---: | ---: |
| Requests per read | 45 | 135 |
| Wall time per read | 4.9 s | 2.7 s |
| Client CPU per read | 14.1 s | 0.5 s |
| Namespaced objects read | 25 | 54 |
| Published record, anchored | 123 KB | 145 KB |
| of which read log | 8 KB | 27 KB |

Where `kubectl proxy` cannot open a unix socket, the reader falls back to one `kubectl get`
per type from the fixed lists in `k8s_client.py`. The read log in the record shows which
types were listed either way.

## What is recorded

`stack_record/graph.py` selects, from what was read, the objects that belong to the stack.
It follows native references only and never selects by kind.

With a target (`--target-ref` or `--target-url`):

1. The traffic path and what it depends on: Gateway, routes of any kind, InferencePool,
   Service, EndpointSlice, Pods, owners and owned objects, mounted ConfigMaps, claims,
   ServiceAccounts, and any `{kind, name}` reference held in `spec`. A selector is also
   matched against Pod templates, so a stack that is scaled to zero when it is read is kept.
2. Objects of any kind that point at the path: a `{kind, name}` reference to a recorded
   object (autoscalers, Gateway API policy attachment), or a `spec.selector` or
   `spec.podSelector` that selects a recorded Pod (NetworkPolicy, PodDisruptionBudget,
   monitors). These are recorded and not followed further, so a shared policy cannot pull
   in another team's stack.
3. Configuration that nothing refers to: an object with a `spec`, no owner, and no link to
   any workload (a ResourceQuota, or a custom resource that is matched by a plain string).

Without a target, the walk starts at every Pod and every object that embeds a Pod template.

Not recorded: objects linked to some other workload, and objects without a `spec` that
nothing uses (a RoleBinding, an unused ConfigMap in the published form, a metrics sample).

## How withheld values are written

The scrub policy (`policies/default_scrub_policy.yaml`) decides which values are published.
A value it withholds is replaced in place by an alias, so a reader can still see where the
same value occurs again.

| Withheld thing | Written as | Same alias when |
| :--- | :--- | :--- |
| Object name, namespace, UID | `pod-9f2c41d07ab3`, `ns-...`, `uid-...` | Same kind and name anywhere in the record |
| Label, annotation, selector, taint, or toleration value; env value; ConfigMap value | `REDACTED_VALUE.9f2c41d07ab3` | Same key and same value |
| Label, annotation, or taint key | `REDACTED_KEY.9f2c41d07ab3` | Same key |
| Address, URL, bucket URI, account, path, volume handle | `<REDACTED_IDENTITY:9f2c41d07ab3>`, `<REDACTED_BUCKET_URI:...>` | Same identifier anywhere, including inside text |
| Label whose value names an object (`kubernetes.io/hostname`, `kubernetes.io/service-name`) | That object's pseudonym | The object's `metadata.name` |
| Secret (token, password, key) | `<REDACTED_SECRET>`, `<REDACTED_ENV>`, `<REDACTED_ARG>` | Never. A secret gets a constant marker. |

- An alias is HMAC-SHA256 over the scope and the value, cut to 12 hex characters, under a
  random 256-bit key that exists only in memory while the record is built. It cannot be
  traced back to the value or compared with an alias in another record.
- A value alias is scoped to its key. A selector term therefore still equals the label it
  selects, and a toleration its taint, while the alias of `"true"` under one key says
  nothing about `"true"` under another.
- Two different values never share an alias. If the 12 characters collide, the later alias
  gets more characters.
- `REDACTED_VALUE.<hex>` and `REDACTED_KEY.<hex>` are valid Kubernetes label values and
  keys, so a scrubbed selector still parses with standard libraries.
- What an alias does not hide: how often a value occurs under one key, and which objects
  share it. That is its purpose. A key whose possible values are few and public (a marker
  label) discloses its value whatever the alias is.

## Layout

| Path | Purpose |
| :--- | :--- |
| `stack_record/contract.py` | Record schema, stack hash, scrubbing entry point, producer-side validation |
| `stack_record/api.py` | `capture_once`, `capture`, `build_k8s_stack_record` |
| `stack_record/k8s_client.py` | `ApiServerReader` (discovery, one connection) and the fallback `KubectlReader`. Every read is logged with the Status the API server returned |
| `stack_record/graph.py` | Selection of the objects that belong to the stack, by native references |
| `stack_record/scrub.py` | Type-preserving projection and aliases, driven by `policies/default_scrub_policy.yaml` |
| `stack_record/publication.py` | Example consumer gate driven by `policies/default_publication_policy.yaml` |
| `stack_record/watch.py` | Optional Pod watch that only triggers extra reads |
| `LIVE_CLUSTER_TEST_PLAN.md` | Tests to run on real clusters, with the results so far |
| `archive/` | Earlier schema iterations, kept for reference and not importable |

## Usage

```bash
# One read, anchored on the benchmark target.
python3 -m stack_record capture -n <serving-ns> -n <gateway-ns> \
    --target-ref InferencePool/<serving-ns>/<pool> -o stack-record.json

# Producer-side validation, then the example consumer gate.
python3 -m stack_record validate stack-record.json
python3 -m stack_record validate --publication-gate stack-record.json

# JSON Schema for other consumers.
python3 -m stack_record export-schema --kind k8s
```

```python
import stack_record

with stack_record.capture(namespaces=["serving"], target_ref="InferencePool/serving/pool") as session:
    run_benchmark()          # call session.checkpoint() between load stages if wanted
record = session.record      # published form; pass scrub=False for the unscrubbed form
```

## Running tests

```bash
cd packages/stack-record
pytest -q
```

The suite has 49 tests. `tests/test_record_schema_and_user_config.py` pins the complete list
of keys the record defines and fails when a field, an enum, or a derived value is added.
`tests/test_aliases_and_discovery_reader.py` covers the aliases, the selection rules, and
the discovery-driven reader against an in-memory API server.
