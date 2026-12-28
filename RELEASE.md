# Release Process

Releases are tag-driven. Pushing a `vX.Y.Z` tag runs
[`publish-on-release.yml`](.github/workflows/publish-on-release.yml), which creates the GitHub
Release, publishes to PyPI, pushes the image to quay.io, and packages the Helm chart.

## Cadence, Versioning, and Support Policy

Follow [docs/versioning.md](docs/versioning.md) when choosing `vX.Y.Z` and applying the 1.x
compatibility contract:

- **Biweekly minor releases (`vX.Y.0`):** Cut from `main` on a biweekly schedule (every second
  Tuesday). Routine minor cuts do not use milestones; they ship whatever is merged and green on
  `main`, held only by open `priority/critical-urgent` bugs. Skip a scheduled cut when only docs
  or cleanup PRs merged since the previous tag.
- **Continuous dev artifacts (`main`):** [`publish-on-change.yml`](.github/workflows/publish-on-change.yml)
  publishes dev Docker images (`:<sha>`, `:main`) and Helm charts (`<ver>-<sha>`) on merge to
  `main`. Manual `workflow_dispatch` runs with an explicit `chart_version` publish only that
  version (no `:latest`). `:latest` is reserved for stable releases, and PyPI is release-only.
- **Post-1.0 deprecation policy:** Deprecate public config fields, CLI flags, or `server.type`
  values for at least one full minor release with runtime warnings before removal in the next major
  release (`v2.0.0`).
- **Post-1.0 support policy:** Fix forward on the latest `1.Y` minor. Cut branch patches
  (`v1.Y.Z`, `Z > 0`) from `release-v1.Y` only for critical bugs or CVEs; older minor branches are
  not backported.
- **Major releases (`v1.0.0`, `v2.0.0`):** Never automated. Major releases require maintainer
  review and a dedicated GitHub Milestone.

## 1. Before the cut

1. Confirm the target branch is ready to cut: no open `priority/critical-urgent` bugs and no
   half-landed feature stack sitting on `main`. For a major release only, also verify every item in
   the major milestone is closed or explicitly deferred.
1. Review the commits merged since the previous tag and draft a short summary of features, metric
   or default-behavior changes, and deprecations.
1. Merge a PR bumping `version` in `pyproject.toml` and `version` and `appVersion` in
   `deploy/inference-perf/Chart.yaml`. The Helm chart `version` and Python package `version` use
   `X.Y.Z` (no leading `v`), while `appVersion`, the Git tag, and the container image tag use
   `vX.Y.Z`. Confirm the required SemVer bump from the commits and `kind/*` labels since the
   previous tag (automated calculation via `scripts/release_version.py plan` is planned under
   #1158) and include the scope summary in the PR body so the reviewer sees the version number
   right next to what is shipping.
1. Confirm PRs since the previous tag carry canonical `kind/*` labels matching
   [`.github/changelog-config.json`](.github/changelog-config.json).
1. Confirm the commit you will tag is green on the target branch (`main` for minors and majors,
   `release-vX.Y` for patches): linting and type checks, unit tests, coverage, and
   `E2E Test on change`. Tag only a merged commit on that branch.
1. Run [`test-release.yml`](.github/workflows/test-release.yml) by `workflow_dispatch` on the
   target branch. It builds the package and uploads it to TestPyPI under a dev version. Fix any
   failure before tagging.

## 2. Cut

A maintainer with write access pushes the tag. For a minor or major cut from `main`:

```sh
git fetch upstream
git tag vX.Y.0 upstream/main
git push upstream vX.Y.0
git push upstream upstream/main:refs/heads/release-vX.Y   # minor branch for future vX.Y.Z patches
```

Keep `deploy/manifests.yaml`, `DEFAULT_IMAGE`, and `_TEMPLATE_IMAGE` in
`tests/optional/harness/runner.py` on `:main` on the `main` branch. If pinning a release branch
(`release-vX.Y`) to a released image, update all three together to
`quay.io/inference-perf/inference-perf:vX.Y.Z` (never `:latest`).

For a patch cut (`vX.Y.Z`, `Z > 0`), cherry-pick fixes onto `release-vX.Y` first and tag that
branch instead of `main`. Push tags from git rather than publishing in the GitHub UI (once
`verify-tag` lands under #1158, pushing from git ensures it runs before the release becomes public).

## 3. What the automation does

- `verify-tag` *(planned under #1158)* will check that `pyproject.toml` and `Chart.yaml` match
  the tag, patch tags come from `release-vX.Y`, and the bump level matches the merged `kind/*`
  labels and `pyproject.toml` diffs.
- `build-and-publish` builds the changelog from labelled PRs since the previous tag and creates
  the GitHub Release.
- `python-package` updates `version` in `pyproject.toml` from the tag, builds the package, and
  uploads it to PyPI (verifying instead of rewriting `pyproject.toml` is planned under #1158).
- `docker` builds `linux/amd64` and `linux/arm64` images natively on their
  respective runners and pushes each architecture by digest.
- `docker-manifest` merges the per-architecture digests into the `vX.Y.Z` and
  `latest` manifest lists.
- `helm-chart` packages `deploy/inference-perf` (chart version `X.Y.Z`, `appVersion` `vX.Y.Z`)
  and pushes it to `oci://quay.io/inference-perf/charts/inference-perf` without a `:latest` alias
  (Helm OCI registries do not support `helm registry copy`).

Watch the run under Actions, "Release Processing". The release notes advertise every artifact, so
fix and re-run any failed job before announcing.

## 4. After the cut

- Put the written summary above the generated changelog in the release body.
- Verify each artifact:
  `pip install inference-perf==X.Y.Z`,
  `docker pull quay.io/inference-perf/inference-perf:vX.Y.Z`,
  `docker buildx imagetools inspect quay.io/inference-perf/inference-perf:vX.Y.Z`,
  `helm show chart oci://quay.io/inference-perf/charts/inference-perf --version X.Y.Z`.
- Announce in [#inference-perf](https://kubernetes.slack.com/?redir=%2Fmessages%2Finference-perf)
  on Kubernetes Slack and link the release page.
