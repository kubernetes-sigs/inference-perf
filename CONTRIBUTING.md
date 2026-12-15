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

## Contributor Ladder

This repository follows the [Kubernetes community membership](https://github.com/kubernetes/community/blob/main/community-membership.md) ladder and the [Kubernetes OWNERS guide](https://github.com/kubernetes/community/blob/main/contributors/guide/owners.md) for generic role definitions, `/lgtm`, `/approve`, and two-phase review. Existing entries in `OWNERS_ALIASES` remain unchanged; the rules below apply only to new nominations.

### Repository roles

See `OWNERS` and `OWNERS_ALIASES` for current handles and path rules, and `config/kubernetes-sigs/sig-scalability/teams.yaml` in `kubernetes/org` for GitHub repository access. A contributor may appear in more than one alias (for example, also in `inference-perf-reviewers` for auto-assignment), and `kubernetes/org` defines teams only for maintainers and admins.

- **`Member`:** Managed through `kubernetes/org` and cannot be overridden here. Any `kubernetes-sigs` member can review and `/lgtm` PRs opened by others.
- **`Reviewer` (`inference-perf-reviewers`):** Auto-assigned to PR reviews by Prow; starts the 3-month clock toward `Approver`.
- **`Approver` (`inference-perf-approvers`):** Grants `/approve` on allowlisted code and docs paths in root `OWNERS`. Follows the upstream requirements as written (including the 3-month `Reviewer` period and in-repo PR counts), with no exception path.
- **`Maintainer` (`inference-perf-maintainers`):** Maps to Kubernetes Subproject Owner. Grants `/approve` on all paths (including releases, `OWNERS`, `OWNERS_ALIASES`, security contacts, CI and repository settings, and root config), plus GitHub `write` access via `kubernetes/org` (alongside `inference-perf-admins` for `admin` access). Adding a `Maintainer` requires both an `OWNERS_ALIASES` PR and a `kubernetes/org` PR for `write` access.
- **`wg-serving-leads`:** Escalation and fallback approvers on root `OWNERS`, not routine sponsors.

### Nomination process

- **Privilege files and isolation:** Root `OWNERS` and `OWNERS_ALIASES` are privilege grants (subdirectory `OWNERS` files, if added, scope reviews and approvals within a directory). PRs touching root `OWNERS` or `OWNERS_ALIASES` must not mix in unrelated changes.
- **Opening a nomination:** Candidates must already be `kubernetes-sigs` org members (Prow's `verify-owners` blocks non-members mechanically). Self-nomination is allowed at all three rungs because maintainer sponsorship is the gate. Open a PR against `OWNERS_ALIASES`, link supporting authored and reviewed PRs in the description, and add `/hold`.
- **Sponsors and windows:** Routine sponsors must be members of `inference-perf-maintainers`. Windows extend when a maintainer is away on holiday or leave.
  - `Reviewer` (standard): 1 sponsor, 7 calendar days (upstream counts).
  - `Reviewer` (exception): 2 sponsors from different organizations, 7 calendar days (see [Reviewer exceptions](#reviewer-exceptions)).
  - `Approver`: 2 sponsors, 14 calendar days (upstream counts). Same-employer sponsors are allowed because the strict upstream 3-month, 10-review, 30-PR bar and 14-day hold still apply, and upstream `Approver` has no employer rule.
  - `Maintainer`: 2 sponsors from different employers, 21 calendar days. Uses a qualitative bar (demonstrated responsibility and technical judgment, no numeric PR count).
- **Two clocks and mandatory `/hold`:** Every nomination PR carries `/hold`, because `kubernetes-sigs` enables auto-approval on approver-opened PRs and a drive-by `/lgtm` could otherwise merge it early. A `/lgtm` from a non-maintainer does not satisfy sponsorship or lift the hold.
  - **Sponsor clock:** Starts when a self-nomination PR opens. If the required sponsors have not commented within the rung's window, the PR expires without prejudice and is added to the next community or maintainer meeting agenda.
  - **Hold clock:** Starts only once all required sponsors have commented, evidence is listed in the PR description, the eligible objectors below are CC'd, and `/hold` is applied.
- **Silence, objections, and resolution:**
  - Eligible blocking objectors are `inference-perf-maintainers` and `inference-perf-approvers` on `Reviewer` PRs, and `inference-perf-maintainers` on `Approver` and `Maintainer` PRs.
  - If the hold clock expires with no written objection in the PR thread from an eligible objector, the nomination passes. A maintainer other than the sponsor who opened or initiated the nomination may lift `/hold` and merge it (or raise it at the next meeting if still unmerged).
  - Off-thread feedback does not stop the clock. On standard (at-or-above-bar) nominations, a written objection must name an undemonstrated responsibility with a pointer, or a documented incident.
  - Affiliation may constrain process and the distribution of authority, never an individual's eligibility. A candidate's employer is not valid grounds for an objection.
  - A written objection posted in the PR thread by an eligible objector stops automatic expiry and moves the nomination to the next community or maintainer meeting, with the outcome recorded in the thread. Unresolved objections are decided there by a majority of `inference-perf-maintainers` (subject to the vendor-neutrality rule below when triggered).

### Reviewer exceptions

A `kubernetes-sigs` member who has not yet met the upstream `Reviewer` in-repo count or tenure requirements may still be added to `inference-perf-reviewers` when all of the following hold:

1. The `OWNERS_ALIASES` PR explains the exception and links concrete substitute evidence, such as sustained review history in related Kubernetes or inference repositories alongside merged PRs here. Staffing need alone is not sufficient.
2. Two maintainers from different organizations support the nomination (the sponsoring maintainer and a second maintainer commenting on the PR).
3. The PR follows the hold-clock, CC, silence, and objection rules above for a `Reviewer` nomination.

### Vendor neutrality

- `Maintainer` nominations require two sponsors from different employers.
- If one employer holds more than half of `inference-perf-maintainers` seats, any contested decision (one that draws a written objection from an eligible objector) requires support from maintainers at two or more employers to pass.
- The project does not impose a hard per-employer seat cap; adopting one would require explicit deferral, job-change, acquisition, and shared-employer rules.

## Mentorship

- [Mentoring Initiatives](https://k8s.dev/community/mentoring) - We have a diverse set of mentorship programs available that are always looking for volunteers!

## Contact Information

- [Slack](https://kubernetes.slack.com/?redir=%2Fmessages%2Finference-perf)
- [Mailing List](https://groups.google.com/forum/#!forum/kubernetes-sig-scale)
