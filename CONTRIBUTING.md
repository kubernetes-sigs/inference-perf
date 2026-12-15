# Contributing Guidelines

Welcome to Kubernetes. We are excited about the prospect of you joining our [community](https://git.k8s.io/community)! The Kubernetes community abides by the CNCF [code of conduct](code-of-conduct.md). Here is an excerpt:

_As contributors and maintainers of this project, and in the interest of fostering an open and welcoming community, we pledge to respect all people who contribute through reporting issues, posting feature requests, updating documentation, submitting pull requests or patches, and other activities._

## Getting Started

We have full documentation on how to get started contributing here:

To contribute to this project, please adhere to the following procedure:

- **Fork the repository** and submit a Pull Request (PR) in accordance with the Kubernetes contribution guidelines below.
- For initial contributions, it is recommended to select an issue designated with the **`good-first-issue`** label.
- **Create an issue** detailing the proposed changes. Upon confirmation of assignment, you may proceed to submit a Pull Request.
- **Initial Setup**: Run `pdm run setup` to install dependencies and set up pre-commit hooks.
- Implement the required code modifications and perform **manual verification** by executing a benchmark run.
- **Include comprehensive unit tests** to validate the changes. You can use `pdm run test:picked` to run tests only on modified files.
- Execute **validation** before pushing:
  - `pdm run check`: Fast check (formatting and linting).
  - `pdm run validate`: Full check (formatting, linting, strict type checking, and CLI-flags doc sync).
  - Both only verify formatting and never rewrite files, so run `pdm run format` to fix any formatting they report.
- Conduct **full test execution and code coverage analysis** using `pdm run test`, `pdm run check:cov` and `pdm run check:mutation` (see [docs/mutation_testing.md](docs/mutation_testing.md)).
- All development commands are defined as pdm scripts; run `pdm run --list` to see the full list with descriptions.
- **Branch Up-to-Date Requirement**: Your branch must be based on the latest `origin/main` before you can push. A pre-push hook enforces this by running `git fetch origin main` automatically. If it fails, you will need to rebase or merge `origin/main`.
- **Submit the Pull Request** utilizing the provided template.

### Regression tests for bug fixes

A PR that fixes a behavioral bug should include the bug's reproduction as a test: a unit test where the bug reproduces in process, an e2e test where it only shows up end to end (a wrong metric in a full run, a report that disagrees with what the server actually sent). The test should fail on the code before the fix and pass after it, and reviewers should ask for it when a fix arrives without one. This is a norm rather than a CI gate: documentation, logging, and dependency changes have nothing to pin, and some fixes are already covered by an existing test. Shipping a fix without its repro should be a deliberate call, not an oversight.

### Resources
- [Contributor License Agreement](https://git.k8s.io/community/CLA.md) - Kubernetes projects require that you sign a Contributor License Agreement (CLA) before we can accept your pull requests
- [Kubernetes Contributor Guide](https://k8s.dev/guide) - Main contributor documentation, or you can just jump directly to the [contributing page](https://k8s.dev/docs/guide/contributing/)
- [Contributor Cheat Sheet](https://k8s.dev/cheatsheet) - Common resources for existing developers

## Reviewer and Approver Roles

This repository follows the [Kubernetes community membership](https://github.com/kubernetes/community/blob/main/community-membership.md) requirements for `Member`, `Reviewer`, and `Approver`. Existing entries in `OWNERS_ALIASES` remain unchanged; the rules below apply only to new nominations.

- **`Member`:** Managed through `kubernetes/org` and cannot be overridden here.
- **`Approver`:** Follows the upstream requirements as written, including the 3-month `Reviewer` period and in-repo PR counts.
- **Evidence:** PRs adding a `Reviewer` or `Approver` in `OWNERS_ALIASES` should link the supporting authored and reviewed PRs in the description.
- **Nominations travel alone:** PRs touching root `OWNERS` or `OWNERS_ALIASES` must not mix in unrelated changes.
- **Reviewing before nomination:** Any `kubernetes-sigs` member can review and `/lgtm` PRs opened by others before being added to `OWNERS_ALIASES`.

### Reviewer exceptions

A `kubernetes-sigs` member who has not yet met the upstream `Reviewer` in-repo count or tenure requirements may still be added to `inference-perf-reviewers` when all of the following hold:

1. The `OWNERS_ALIASES` PR explains the exception and links concrete substitute evidence, such as sustained review history in related Kubernetes or inference repositories alongside merged PRs here. Staffing need alone is not sufficient.
2. Two maintainers from different organizations support the nomination (the sponsoring maintainer and a second maintainer commenting on the PR).
3. All other members of `inference-perf-maintainers` and `inference-perf-approvers` are CC'd, and the PR stays open under `/hold` for at least 7 calendar days once both maintainers have commented, evidence is listed, CCs are posted, and `/hold` is applied (extended when a maintainer is away on holiday or leave).

If the hold window expires with no written objection in the PR thread from a member of `inference-perf-maintainers` or `inference-perf-approvers`, the nomination passes, and a maintainer other than the sponsoring maintainer may lift `/hold` and merge it. A `/lgtm` from a non-maintainer does not satisfy sponsorship or lift the hold. Off-thread feedback does not stop the clock. A written objection posted in the PR thread by a member of `inference-perf-maintainers` or `inference-perf-approvers` stops automatic expiry and moves the nomination to the next community or maintainer meeting, with the outcome recorded in the thread. A candidate's employer is not valid grounds for an objection.

## Mentorship

- [Mentoring Initiatives](https://k8s.dev/community/mentoring) - We have a diverse set of mentorship programs available that are always looking for volunteers!

## Contact Information

- [Slack](https://kubernetes.slack.com/?redir=%2Fmessages%2Finference-perf)
- [Mailing List](https://groups.google.com/forum/#!forum/kubernetes-sig-scale)
