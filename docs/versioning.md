# Versioning and Stability Policy

`inference-perf` follows Semantic Versioning (`vX.Y.Z`). This document defines what each version
segment promises, which surfaces are covered by the 1.x compatibility contract, and how releases
are scoped and verified.

This policy applies to users upgrading `inference-perf`, contributors labeling pull requests, and
maintainers cutting releases. It consolidates the stability rules for CLI and YAML configuration,
benchmark reports, runtime Prometheus metrics ([runtime_metrics.md](./runtime_metrics.md)), model
server types (#931), and the public Python API (#911).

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
  include removing a deprecated config key, CLI flag, `server.type` value, or report field,
  changing a public `#911` Python signature incompatibly, or demoting a previously stable surface
  out of the contract.
- **`X.(Y+1).0` (minor):** Backward-compatible changes from `main`. Includes new features, additive
  config, CLI, report, and public API surfaces, new runtime dependencies, deprecations that keep
  existing spellings working with a warning, metric stability promotions (`ALPHA` to `BETA` to
  `STABLE`), internal refactors, and documented measurement bug fixes.
- **`X.Y.(Z+1)` (patch, `Z > 0`):** Bug fixes only, cut from `release-vX.Y`. A patch adds no new
  features, no new runtime dependencies, no metric promotions, and breaks no Tier 1 or Tier 2
  compatibility test from `vX.Y.0`.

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
| **Public Python API** (#911 package) | Only symbols explicitly re-exported by the #911 package (`Record`, `EndpointShape` and its payload types, `RequestLifecycleMetric`, `SessionLifecycleMetric`, and the report schema), including module paths and `model_dump` / `model_validate` round trips. | Additive types, optional parameters with defaults, and new subclasses. | Renaming, removing, or incompatibly changing exported symbols, module paths, or signatures. |

### Model server support tiers

A model server type listed as verified must have an end-to-end test running in CI and a
metric-name golden test (#669). A server type that lacks either is marked experimental rather than
verified.

## What is outside the 1.x stability contract

To avoid blocking internal cleanup or metric accuracy fixes, the following are explicitly outside
the `1.x` compatibility contract:

- **Internal Python modules:** Everything outside the #911 public package is internal and may
  change in any minor or patch release. In particular, the internal Pydantic `Config` Python
  classes are not part of the public Python API; YAML-compatible changes to internal field types
  (such as `str` to `SecretStr` in #788) are not breaking changes.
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

Before removing a stable config field, CLI flag, `server.type` value, or public Python symbol:

1. Add the replacement and mark the old spelling deprecated in a minor release, stating the reason
   and the target removal release (for example, `load.stages[].timeout` in #786 or legacy
   `Distribution` blocks in #882).
2. Keep the old spelling working via a translation shim and emit a warning once at config load or
   first use.
3. Keep the deprecated spelling for at least one full minor release, and remove it only in the next
   major release.

### Supported release branches

Only the latest `1.Y` minor release branch (`release-v1.Y`) receives bug-fix and security patches
(`1.Y.Z`). Older minor branches are not backported. Users on an older minor upgrade to the latest
`1.Y` release to receive fixes.

### Python version floor

Raising `requires-python` (`>=3.12` for `inference-perf`, `>=3.10` for the #911 public API
package) is allowed in a minor release once the dropped Python version reaches upstream
end-of-life. Dropping a Python version that is still supported upstream requires a major release.

## Planned release automation and compatibility checks (#1158)

The enforcement checks below are tracked in #1158 and roll out in two phases ahead of `v1.0.0`.
All compatibility checks compare `previous_tag..head`, never sums of per-PR diffs, so mid-cycle
iteration on unreleased features (such as #740 followed by #884) is not misread as a breaking
removal.

### 1. Version calculation from PR labels and packaging diffs

PR `kind/*` labels (#868) are the single source of truth for both version calculation and
changelog generation. The planned Draft GitHub Release workflow inspects `previous_tag..main` and
computes the proposed next version by taking the highest level triggered:

- **Major (`(X+1).0.0`, post-1.0):** Any PR carrying `kind/api-change` (breaking removal or
  incompatible contract change), or any Tier 1 compatibility failure against the previous tag.
- **Minor (`X.(Y+1).0`):** Any PR carrying `kind/feature` or `kind/deprecation`, any added runtime
  dependency or CLI script in `pyproject.toml`, any Tier 2 golden failure against the previous
  tag, or any `0.Y.0` cut from `main` pre-1.0.
- **Patch (`X.Y.(Z+1)`):** Only `kind/bug` (plus optional `kind/cleanup` or `kind/documentation`)
  cherry-picked onto `release-vX.Y`, with both Tier 1 and Tier 2 checks passing.

Updates to existing runtime dependency pins follow PR `kind/*` intent: bug-fix or CVE pin bumps
(`kind/bug`) are permitted in patch releases on `release-vX.Y`, while feature-enabling upgrades
(`kind/feature`) trigger a minor release. Changed pins are still surfaced in the Draft Release
notes for reviewer visibility.

Automated workflows prepare a Draft GitHub Release showing the proposed tag right above the full
changelog; they never auto-publish to PyPI or quay.io on a timer. A maintainer always reviews the
Draft Release and confirms `main` has no half-landed feature stack before tagging.

### 2. Pre-publish tag verification (`verify-tag`)

Before `publish-on-release.yml` builds or uploads any artifact, a pre-publish gate verifies:

- `pyproject.toml` version and `deploy/inference-perf/Chart.yaml` version match the pushed
  `vX.Y.Z` tag.
- Any patch tag (`vX.Y.Z`, `Z > 0`) lives on `release-vX.Y` and carries no `kind/feature`,
  `kind/deprecation`, `kind/api-change`, or added runtime dependencies since `vX.Y.0`.
- Post-1.0: Tier 1 compatibility passes on non-major tags, and Tier 2 compatibility passes on
  patch tags.

### 3. Two-tier cross-version compatibility checks (post-1.0)

At release time, CI runs two compatibility suites from the previous release tag against `head`:

- **Tier 1 (API and schema compatibility, gates `MAJOR`):**
  1. Diffs `Config.model_json_schema()` between `previous_tag` and `head` (ignoring `description`
     and `title`, and normalizing timestamp defaults). Flags removed models, removed properties or
     enum values, new required fields, and narrowed types.
  2. Validates the frozen YAML config corpus from `previous_tag` through `head`'s strict `Config`
     loader.
  3. Validates emitted benchmark report JSON and `BR0.2` partials against the `previous_tag`
     report schemas.
  4. Runs the #911 public package signature and `EndpointShape` conformance suite.
  Deleting or weakening an existing Tier 1 assertion weakens the contract and requires a `MAJOR`
  bump. Adding a new Tier 1 assertion expands the contract and belongs in a `MINOR` bump.
- **Tier 2 (measurement and default-behavior goldens, blocks `PATCH`):**
  Runs the curated black-box subset of `e2e/tests/` from `previous_tag` unmodified against `head`'s
  installed CLI. Marked Tier 2 test files may not import `inference_perf.*` internals, so they run
  cleanly across versions. A Tier 2 failure blocks a patch release and requires at least a minor
  release with a release note explaining the measurement or behavior delta.
