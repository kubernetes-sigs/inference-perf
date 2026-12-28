# Versioning and Stability Policy

`inference-perf` follows Semantic Versioning (`vX.Y.Z`). This document defines what each version
segment promises, which surfaces are covered by the 1.x compatibility contract, and how releases
are scoped and verified.

This policy applies to users upgrading `inference-perf`, contributors labeling pull requests, and
maintainers cutting releases. It consolidates the stability rules for CLI and YAML configuration,
benchmark reports, runtime Prometheus metrics ([runtime_metrics.md](./runtime_metrics.md)), and model
server types (#931).

## Version numbers

### Pre-1.0 (`0.Y.Z`)

While the major version is `0`, the public surface is still converging toward 1.0 and carries no
long-term compatibility guarantee. Even so, minor and patch bumps keep clear meanings so users can
read the changelog without surprises:

- **`0.Y.0` (minor):** Cut from `main` whenever the diff since the previous tag includes any new
  feature, deprecation, new runtime dependency, config or report schema addition, or
  metric and default-behavior change. Routine minor cuts ship whatever is merged and green on
  `main`; unfinished subprojects span multiple minors and are never a reason to tag a feature cut
  as a patch.
- **`0.Y.Z` (patch, `Z > 0`):** Bug fixes only. Cut from a `release-v0.Y` branch by cherry-picking
  fixes, never from `main` once features have landed.

### Post-1.0 (`X.Y.Z`, starting at `v1.0.0`)

Starting with `v1.0.0`, every version bump reflects caller impact against the 1.x stability
contract defined below:

- **`(X+1).0.0` (major):** Breaks or weakens any surface inside the stability contract. Examples
  include removing a deprecated config key, CLI flag, `server.type` value, or report field, or
  demoting a previously stable surface out of the contract.
- **`X.(Y+1).0` (minor):** Backward-compatible changes from `main`. Includes new features, additive
  config, CLI, and report surfaces, new runtime dependencies, deprecations that keep existing
  spellings working with a warning, metric stability promotions (`ALPHA` to `BETA` to `STABLE`),
  internal refactors, and documented measurement bug fixes.
- **`X.Y.(Z+1)` (patch, `Z > 0`):** Bug fixes only, cut from `release-vX.Y`. A patch adds no new
  features, no new runtime dependencies, no metric promotions, and alters no frozen compatibility
  or measurement contract tests.

Version numbers describe what actually shipped in the diff, not the size of an internal rewrite.
Rewriting internal loadgen or datagen code stays inside `1.x` as long as the public contract still
passes. Deleting one deprecated config field requires a major bump even if the diff is five lines.

### Milestones and subprojects

GitHub Milestones are reserved strictly for major releases (`v1.0.0`, and later `v2.0.0`) that
have explicit scope gates. Routine minor releases do not use milestones or release-tracking
issues: they ship whatever is merged and green on `main`, held only by open
`priority/critical-urgent` bugs. Long-running workstreams are tracked in `[subproject]` issues
that span as many minor releases as needed.

## What is inside the 1.x stability contract

Only the surfaces listed below carry a `1.x` compatibility promise:

| Surface | Stability promise in `1.x` | Minor (`1.Y.0`) | Major (`2.0.0`) |
|---|---|---|---|
| **YAML config schema** (`inference_perf/config/`) | YAML-level compatibility. Every valid `1.0` config continues to load and run without error. | New optional fields, new enum values, relaxed constraints, and deprecation shims that warn at load time. | Removing a field or enum value, adding a required field without a default, or narrowing validation so a valid `1.x` config fails. |
| **CLI interface** (`inference-perf`, `inference-perf-convert`) | Existing flags, subcommands, and exit-code semantics remain valid. | New subcommands or optional flags. | Removing or renaming flags without an alias, or changing exit-code semantics. |
| **Benchmark reports** (per-stage summary, lifecycle reports, `llmd-benchmark-report` (`BR0.2`) partials, Prometheus summary) | Existing field names and types stay compatible for downstream parsers. | Adding new fields or optional sections. | Removing, renaming, or retyping an existing report field. |
| **Model server types** (`server.type`, per #931) | Verified server types remain selectable for the current major version. | Marking a server type deprecated with a load-time warning, reason, and target removal release; adding a new type. | Removing a deprecated server type (for example, TGI deprecated in `v1.0.0` and removed in `v2.0.0`). |
| **Runtime Prometheus metrics** (`/metrics`, per [runtime_metrics.md](./runtime_metrics.md)) | Per-metric `ALPHA`, `BETA`, and `STABLE` levels. `STABLE` metric names, types, and label names stay fixed for the current major version. | Promoting a metric (`ALPHA` to `BETA`, `BETA` to `STABLE`), adding new metrics, or changing `ALPHA` metrics. | Removing a `STABLE` metric. |

### Exit codes

| Exit code | `inference-perf` | `inference-perf-convert` |
|---|---|---|
| 0 | The run finished, also when requests failed, or `--analyze` wrote its analysis. | The arguments were converted. |
| 1 | The run or the analysis did not finish, for example because the config does not load. | The converter's own arguments or the peer tool's are not valid. |
| 2 | The command line is not valid, for example an unknown flag. | The conversion is refused and no config is written. |

### Model server support tiers

A model server type listed as verified must have an end-to-end test running in CI and a
metric-name golden test (#669). A server type that lacks either is marked experimental rather than
verified.

## What is outside the 1.x stability contract

To avoid blocking internal cleanup or metric accuracy fixes, the following are explicitly outside
the `1.x` compatibility contract:

- **Python internals (no public Python API):** `inference-perf` does not expose a public Python API
  in `1.x`. All Python modules, classes, and functions are internal and may change in any minor or
  patch release. In particular, the internal Pydantic `Config` Python classes are not part of a
  public API; YAML-compatible changes to internal field types (such as `str` to `SecretStr` in
  #788) are not breaking changes.
- **Experimental surfaces:** Features explicitly marked experimental in docs or config (such as
  `load.type: batch` in #1119) and `ALPHA` runtime metrics may change or be removed in any minor
  release.
- **Cross-minor random number generator (RNG) bit-identity:** Seeded runs remain deterministic
  within a release, but exact sampled draws are not guaranteed to match across minor versions when
  a deprecation shim or sampler refactor lands (for example, #882).
- **Measurement bug fixes:** Fixing a demonstrably wrong metric calculation (such as counting
  reasoning tokens in TTFT in #694, or fixing the `achieved_rate` denominator in #1055) is never
  permitted in a patch release. It ships in a minor release with an explicit measurement-change
  callout in the release notes rather than forcing a major bump.
- **Console output formatting:** Human-readable log lines and rich CLI summary table layout are
  not machine-parseable contracts. Downstream tooling should read the JSON or `BR0.2` report files.

## Deprecation, support window, and Python floor

### Deprecations

Before removing a stable config field, CLI flag, or `server.type` value:

1. Add the replacement and mark the old spelling deprecated in a minor release, stating the reason
   and the target removal release (for example, `load.stages[].timeout` in #786 or legacy
   `Distribution` blocks in #882).
2. Keep the old spelling working via a translation shim and emit a warning once at config load or
   first use.
3. Keep the deprecated spelling for at least one full minor release, and remove it only in the next
   major release.

### Supported release branches

Fix forward on the latest `1.Y` minor release. Only the latest `1.Y` minor branch (`release-v1.Y`)
receives branch patches (`1.Y.Z`), and only for critical bugs or CVEs. Older minor branches are not
backported; users on an older minor upgrade to the latest `1.Y` release to receive fixes.

### Python version floor

Raising `requires-python` (currently `>=3.12`) is allowed in a minor release once the dropped
Python version reaches upstream end-of-life. Dropping a Python version that is still supported
upstream requires a major release.

### Supported versions

A version is supported when a test covers it. The lists below are that set for `1.x`.

**Python.** Unit tests (`.github/workflows/unit_test.yml`) run on Python 3.12, 3.13, and 3.14.
Those three are supported. `requires-python` stays `>=3.12` with no upper cap, so 3.15 and newer
are allowed to install and are untested. Coverage, mutation, formatting, release verification, and
the PyPI publish job stay on 3.13. When the floor may be raised is the rule in
[Python version floor](#python-version-floor).

**Kubernetes.** The Helm chart's core objects are a `batch/v1` Job, a `v1` ConfigMap, and a `v1`
Secret. They are expected to work on Kubernetes versions inside the
[upstream support window](https://kubernetes.io/docs/setup/release/version-skew-policy/#supported-versions).
CI does not apply the chart to a cluster. It does render the chart with `helm template` in
`TestChartMetricsRendering`
(`tests/required/observability/test_deploy_metrics_port.py`), which checks rendering, the metrics
port, and monitor wiring. That is not `helm lint` and not a running Job.

`PodMonitor` (`monitoring.coreos.com/v1`) and `PodMonitoring` (`monitoring.googleapis.com/v1`) are
optional and off by default (`metrics.podMonitor.enabled` and `metrics.podMonitoring.enabled`).
Turning one on requires the Prometheus Operator CRDs or the Google Cloud Managed Service for
Prometheus CRDs.

The hand-run live tier (`tests/optional/test_live.py`, marked `@pytest.mark.live`) applies
`deploy/manifests.yaml`, a `batch/v1` Job. It does not install the Helm chart
(`deploy/inference-perf`) and it records no cluster version.

**Container images.** On `main`, and for releases after #1202 (`v1.0.0` and later), published
images are `linux/amd64` and `linux/arm64`. `publish-on-change.yml` and `publish-on-release.yml`
build and push each platform natively. CI does not run those images after the build. `v0.7.1` is
`linux/amd64` only. The image is built from `python:3.12.11-alpine3.22`.

Unit tests run on Linux amd64 (`ubuntu-latest`). End-to-end tests run on Linux arm64
(`ubuntu-24.04-arm`, under Nix, on Python 3.13). Neither job executes the Alpine image, and
neither covers macOS or Windows.

## Planned release automation and compatibility checks (#1158)

The enforcement checks below are tracked in #1158 and roll out ahead of `v1.0.0`. Release
automation stays agnostic to internal implementation details (relying only on git tags, branches,
PR `kind/*` labels, and `pyproject.toml`), while `1.x` compatibility lives in ordinary PR tests
so future architectural shifts do not fight release-blocking scripts.

### 1. Version calculation from PR labels and packaging diffs

PR `kind/*` labels are required before merge and serve as the single source of truth for both
version calculation and changelog generation. `scripts/release_version.py plan` inspects
`previous_tag..head` and computes the proposed next version by taking the highest level triggered:

- **Major (`(X+1).0.0`, post-1.0):** Any PR carrying `kind/api-change` (breaking removal or
  incompatible contract change) or removing a CLI script in `pyproject.toml`.
- **Minor (`X.(Y+1).0`):** Any PR carrying `kind/feature` or `kind/deprecation`, any added runtime
  dependency or CLI script in `pyproject.toml`, or any `0.Y.0` cut from `main` pre-1.0.
- **Patch (`X.Y.(Z+1)`):** Only `kind/bug` (plus optional `kind/cleanup` or `kind/documentation`)
  cherry-picked onto `release-vX.Y`.

Updates to existing runtime dependency pins follow PR `kind/*` intent: bug-fix or CVE pin bumps
(`kind/bug`) are permitted in patch releases on `release-vX.Y`, while feature-enabling upgrades
(`kind/feature`) trigger a minor release. Changed pins are printed in `plan` output for reviewer
visibility.

### 2. Pre-publish tag verification (`verify-tag`)

Before `publish-on-release.yml` builds or uploads any artifact, a pre-publish gate verifies:

- `pyproject.toml` and `Chart.yaml` versions match the pushed `vX.Y.Z` tag.
- Any patch tag (`vX.Y.Z`, `Z > 0`) lives on `release-vX.Y` and carries no `kind/feature`,
  `kind/deprecation`, `kind/api-change`, or added runtime dependencies since `vX.Y.0`.
- Post-1.0: non-major tags carry no `kind/api-change` PRs or removed CLI scripts.

### 3. Frozen compatibility tests and `OWNERS` guard (post-1.0)

`1.x` compatibility is enforced at PR time rather than through cross-tag checkout scripts at
release time:

- **Frozen compatibility suite (`tests/required/compat/`):** Holds representative `v1.0` YAML
  configs and `BR0.2` report validation (`validate()`) checks. Runs in normal `unit-tests` CI on
  every PR so accidental breaking changes fail before merge.
- **Prow `OWNERS` guard:** `tests/required/compat/OWNERS` (`no_parent_owners: true`, approvers
  limited to `inference-perf-maintainers`, with optional Prow `owners-label`) requires explicit
  maintainer approval before any PR can alter, weaken, or delete a frozen compatibility test.
- **Measurement goldens:** Existing `e2e/` golden tests stay in normal PR CI; fixing a wrong
  metric formula updates the golden in a minor release with a release-note callout rather than
  forcing a major bump. When `v2.0.0` intentionally changes architecture, a maintainer approves
  replacing or removing `tests/required/compat/` in that PR.
