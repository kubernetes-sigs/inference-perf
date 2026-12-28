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
"""Compute and verify semantic release versions for inference-perf.

Uses Python standard library modules only so CI release jobs can run without
installing project dependencies. Rules follow docs/versioning.md.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from functools import total_ordering
from pathlib import Path

KIND_API_CHANGE = "kind/api-change"
KIND_DEPRECATION = "kind/deprecation"
KIND_FEATURE = "kind/feature"
KIND_BUG = "kind/bug"
KIND_CLEANUP = "kind/cleanup"
KIND_DOCUMENTATION = "kind/documentation"

ALLOWED_KIND_LABELS: frozenset[str] = frozenset(
    {
        KIND_API_CHANGE,
        KIND_DEPRECATION,
        KIND_FEATURE,
        KIND_BUG,
        KIND_CLEANUP,
        KIND_DOCUMENTATION,
    }
)

PYPROJECT_PATH = "pyproject.toml"
CHART_PATH = "deploy/inference-perf/Chart.yaml"

VERSION_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z][0-9A-Za-z.-]*))?$")
PEP440_PRERELEASE_RE = re.compile(r"^(alpha|a|beta|b|rc)\.?(\d+)$", re.IGNORECASE)
PR_NUMBER_RE = re.compile(r"\(#(\d+)\)\s*$")
REQ_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+")
CHART_VERSION_RE = re.compile(r"^version:\s*[\"']?([^\"'\s#]+)[\"']?\s*$", re.MULTILINE)
CHART_APP_VERSION_RE = re.compile(r"^appVersion:\s*[\"']?([^\"'\s#]+)[\"']?\s*$", re.MULTILINE)


class BumpLevel(Enum):
    NONE = "none"
    PATCH = "patch"
    MINOR = "minor"
    MAJOR = "major"


def _prerelease_key(prerelease: str) -> tuple[tuple[int, int, str], ...]:
    return tuple((0, int(part), "") if part.isdigit() else (1, 0, part) for part in prerelease.split("."))


@total_ordering
@dataclass(frozen=True)
class Version:
    major: int
    minor: int
    patch: int
    prerelease: str | None = None

    def _sort_key(self) -> tuple[int, int, int, int, tuple[tuple[int, int, str], ...]]:
        if self.prerelease is None:
            return (self.major, self.minor, self.patch, 1, ())
        return (self.major, self.minor, self.patch, 0, _prerelease_key(self.prerelease))

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._sort_key() < other._sort_key()

    @property
    def is_prerelease(self) -> bool:
        return self.prerelease is not None

    @property
    def semver(self) -> str:
        base = f"{self.major}.{self.minor}.{self.patch}"
        return f"{base}-{self.prerelease}" if self.prerelease else base

    @property
    def tag(self) -> str:
        return f"v{self.semver}"

    @property
    def pep440(self) -> str:
        base = f"{self.major}.{self.minor}.{self.patch}"
        if not self.prerelease:
            return base
        match = PEP440_PRERELEASE_RE.match(self.prerelease)
        if not match:
            return f"{base}-{self.prerelease}"
        prefix_map = {"alpha": "a", "a": "a", "beta": "b", "b": "b", "rc": "rc"}
        return f"{base}{prefix_map[match.group(1).lower()]}{match.group(2)}"

    @property
    def release_branch(self) -> str:
        return f"release-v{self.major}.{self.minor}"

    def bump(self, level: BumpLevel) -> Version:
        if level == BumpLevel.MAJOR:
            return Version(self.major + 1, 0, 0)
        if level == BumpLevel.MINOR:
            return Version(self.major, self.minor + 1, 0)
        if level == BumpLevel.PATCH:
            return Version(self.major, self.minor, self.patch + 1)
        return self


@dataclass(frozen=True)
class MergedPR:
    number: int
    title: str
    labels: tuple[str, ...]

    @property
    def kind_labels(self) -> tuple[str, ...]:
        return tuple(sorted(label for label in self.labels if label in ALLOWED_KIND_LABELS))


@dataclass(frozen=True)
class PackagingDiff:
    deps_added: tuple[str, ...] = ()
    deps_changed: tuple[str, ...] = ()
    scripts_added: tuple[str, ...] = ()
    scripts_removed: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReleaseEvaluation:
    previous: Version
    required_bump: BumpLevel
    proposed: Version | None
    major_reasons: tuple[str, ...] = ()
    minor_reasons: tuple[str, ...] = ()
    patch_reasons: tuple[str, ...] = ()
    unlabeled_prs: tuple[int, ...] = ()
    multi_labeled_prs: tuple[int, ...] = ()
    non_pr_commits: tuple[str, ...] = ()


@dataclass(frozen=True)
class ArtifactVersions:
    pyproject_version: str
    chart_version: str
    chart_app_version: str


def parse_version(raw: str) -> Version:
    match = VERSION_RE.match(raw.strip())
    if not match:
        raise ValueError(f"Invalid semantic version: {raw!r} (expected vX.Y.Z or vX.Y.Z-rc.N)")
    return Version(
        major=int(match.group(1)),
        minor=int(match.group(2)),
        patch=int(match.group(3)),
        prerelease=match.group(4),
    )


def _normalize_pkg_name(requirement: str) -> str:
    match = REQ_NAME_RE.match(requirement.strip())
    name = match.group(0) if match else requirement.strip()
    return re.sub(r"[-_.]+", "-", name).lower()


def _parse_pyproject_packaging(source: str | None) -> tuple[dict[str, str], dict[str, str]]:
    if not source:
        return {}, {}
    data = tomllib.loads(source)
    project = data.get("project")
    if not isinstance(project, dict):
        return {}, {}
    deps: dict[str, str] = {}
    raw_deps = project.get("dependencies", [])
    if isinstance(raw_deps, list):
        for item in raw_deps:
            if isinstance(item, str):
                deps[_normalize_pkg_name(item)] = item.strip()
    scripts: dict[str, str] = {}
    raw_scripts = project.get("scripts", {})
    if isinstance(raw_scripts, dict):
        for key, value in raw_scripts.items():
            if isinstance(key, str) and isinstance(value, str):
                scripts[key] = value
    return deps, scripts


def compute_packaging_diff(old_pyproject: str | None, new_pyproject: str | None) -> PackagingDiff:
    old_deps, old_scripts = _parse_pyproject_packaging(old_pyproject)
    new_deps, new_scripts = _parse_pyproject_packaging(new_pyproject)
    return PackagingDiff(
        deps_added=tuple(new_deps[k] for k in sorted(new_deps.keys() - old_deps.keys())),
        deps_changed=tuple(
            f"{old_deps[k]} -> {new_deps[k]}" for k in sorted(old_deps.keys() & new_deps.keys()) if old_deps[k] != new_deps[k]
        ),
        scripts_added=tuple(sorted(new_scripts.keys() - old_scripts.keys())),
        scripts_removed=tuple(sorted(old_scripts.keys() - new_scripts.keys())),
    )


def parse_artifact_versions(pyproject_text: str, chart_text: str) -> ArtifactVersions:
    pyproject_data = tomllib.loads(pyproject_text)
    project = pyproject_data.get("project")
    if not isinstance(project, dict) or not isinstance(project.get("version"), str):
        raise ValueError(f"{PYPROJECT_PATH} is missing [project].version")
    chart_ver_match = CHART_VERSION_RE.search(chart_text)
    chart_app_match = CHART_APP_VERSION_RE.search(chart_text)
    if not chart_ver_match or not chart_app_match:
        raise ValueError(f"{CHART_PATH} must define both version and appVersion")
    return ArtifactVersions(
        pyproject_version=project["version"].strip(),
        chart_version=chart_ver_match.group(1),
        chart_app_version=chart_app_match.group(1),
    )


def evaluate_release(
    previous: Version,
    prs: Sequence[MergedPR],
    packaging_diff: PackagingDiff,
    non_pr_commits: Sequence[str] = (),
) -> ReleaseEvaluation:
    major_reasons: list[str] = []
    minor_reasons: list[str] = []
    patch_reasons: list[str] = []
    unlabeled: list[int] = []
    multi_labeled: list[int] = []

    for pr in prs:
        kinds = pr.kind_labels
        if not kinds:
            unlabeled.append(pr.number)
            continue
        if len(kinds) > 1:
            # Legal: require_kind.yml asks for at least one canonical kind. Every kind counts below, so the highest
            # one decides the bump. plan lists these PRs, since the release notes show each under every kind.
            multi_labeled.append(pr.number)
        if KIND_API_CHANGE in kinds:
            major_reasons.append(f"#{pr.number} ({KIND_API_CHANGE}): {pr.title}")
        if KIND_FEATURE in kinds:
            minor_reasons.append(f"#{pr.number} ({KIND_FEATURE}): {pr.title}")
        if KIND_DEPRECATION in kinds:
            minor_reasons.append(f"#{pr.number} ({KIND_DEPRECATION}): {pr.title}")
        if KIND_BUG in kinds:
            patch_reasons.append(f"#{pr.number} ({KIND_BUG}): {pr.title}")

    for script in packaging_diff.scripts_removed:
        major_reasons.append(f"Removed CLI script in {PYPROJECT_PATH}: {script}")
    for script in packaging_diff.scripts_added:
        minor_reasons.append(f"Added CLI script in {PYPROJECT_PATH}: {script}")
    for dep in packaging_diff.deps_added:
        minor_reasons.append(f"Added runtime dependency in {PYPROJECT_PATH}: {dep}")

    if previous.major == 0:
        if major_reasons or minor_reasons:
            required = BumpLevel.MINOR
        elif patch_reasons:
            required = BumpLevel.PATCH
        else:
            required = BumpLevel.NONE
    elif major_reasons:
        required = BumpLevel.MAJOR
    elif minor_reasons:
        required = BumpLevel.MINOR
    elif patch_reasons:
        required = BumpLevel.PATCH
    else:
        required = BumpLevel.NONE

    proposed = None if required == BumpLevel.NONE else previous.bump(required)
    return ReleaseEvaluation(
        previous=previous,
        required_bump=required,
        proposed=proposed,
        major_reasons=tuple(major_reasons),
        minor_reasons=tuple(minor_reasons),
        patch_reasons=tuple(patch_reasons),
        unlabeled_prs=tuple(unlabeled),
        multi_labeled_prs=tuple(multi_labeled),
        non_pr_commits=tuple(non_pr_commits),
    )


def classify_tag_bump(previous: Version, tag: Version) -> BumpLevel | None:
    """Return the bump level from previous to tag, or None if the step skips versions or goes backwards."""
    if tag.is_prerelease:
        return None
    for level in (BumpLevel.PATCH, BumpLevel.MINOR, BumpLevel.MAJOR):
        if tag == previous.bump(level):
            return level
    return None


def verify_tag(
    tag: Version,
    evaluation: ReleaseEvaluation,
    artifacts: ArtifactVersions,
    on_release_branch: bool,
    strict_labels: bool = False,
    base_version_released: bool = False,
) -> list[str]:
    """Validate a candidate release tag against artifact versions, SemVer progression, and PR metadata.

    base_version_released says whether a stable tag for a prerelease tag's X.Y.Z already exists.
    """
    errors: list[str] = []

    if artifacts.pyproject_version != tag.pep440:
        errors.append(
            f"{PYPROJECT_PATH} version is {artifacts.pyproject_version!r}, expected {tag.pep440!r} for tag {tag.tag}."
        )
    if artifacts.chart_version != tag.semver:
        errors.append(f"{CHART_PATH} version is {artifacts.chart_version!r}, expected {tag.semver!r} for tag {tag.tag}.")
    if artifacts.chart_app_version != tag.tag:
        errors.append(f"{CHART_PATH} appVersion is {artifacts.chart_app_version!r}, expected {tag.tag!r} for tag {tag.tag}.")

    if tag.is_prerelease:
        # find_previous_stable_tag leaves out the stable tag of the same X.Y.Z, so the comparison below cannot see it.
        if base_version_released:
            released = Version(tag.major, tag.minor, tag.patch).tag
            errors.append(f"Prerelease tag {tag.tag} targets {released}, which is already released.")
        if (tag.major, tag.minor, tag.patch) <= (
            evaluation.previous.major,
            evaluation.previous.minor,
            evaluation.previous.patch,
        ):
            errors.append(
                f"Prerelease tag {tag.tag} must target a version newer than previous release {evaluation.previous.tag}."
            )
        return errors

    actual_bump = classify_tag_bump(evaluation.previous, tag)
    if actual_bump is None:
        allowed = ", ".join(
            evaluation.previous.bump(level).tag for level in (BumpLevel.PATCH, BumpLevel.MINOR, BumpLevel.MAJOR)
        )
        errors.append(
            f"Tag {tag.tag} is not a valid next version after {evaluation.previous.tag}. Allowed next tags: {allowed}."
        )
        return errors

    if actual_bump == BumpLevel.PATCH:
        if not on_release_branch:
            errors.append(
                f"Patch tag {tag.tag} must be cut from branch {tag.release_branch} "
                f"(tag commit is not reachable from {tag.release_branch})."
            )
        if evaluation.unlabeled_prs:
            nums = ", ".join(f"#{n}" for n in evaluation.unlabeled_prs)
            errors.append(f"Patch tag {tag.tag} cannot include unlabeled PRs (add a kind/* label first): {nums}.")
        if evaluation.non_pr_commits:
            shas = ", ".join(evaluation.non_pr_commits[:5])
            errors.append(f"Patch tag {tag.tag} includes commits with no linked PR: {shas}.")

    if strict_labels and evaluation.unlabeled_prs and actual_bump != BumpLevel.PATCH:
        nums = ", ".join(f"#{n}" for n in evaluation.unlabeled_prs)
        errors.append(f"Unlabeled PRs found with --strict-labels enabled: {nums}.")

    bump_rank = {BumpLevel.NONE: 0, BumpLevel.PATCH: 1, BumpLevel.MINOR: 2, BumpLevel.MAJOR: 3}
    if bump_rank[actual_bump] < bump_rank[evaluation.required_bump]:
        # Before 1.0 a kind/api-change PR requires a minor bump, so its reason is in major_reasons.
        reasons = (
            list(evaluation.major_reasons)
            if evaluation.required_bump == BumpLevel.MAJOR
            else [*evaluation.major_reasons, *evaluation.minor_reasons]
        )
        sample = "; ".join(reasons[:8])
        more = f" (+{len(reasons) - 8} more)" if len(reasons) > 8 else ""
        expected_tag = evaluation.previous.bump(evaluation.required_bump).tag
        errors.append(
            f"Tag {tag.tag} ({actual_bump.value}) under-bumps required {evaluation.required_bump.value} "
            f"version {expected_tag}. Triggering changes: {sample}{more}."
        )

    return errors


# --- Git & GitHub helpers (IO boundary) ---


def _git(repo_root: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=repo_root, check=True, capture_output=True, text=True)
    return proc.stdout


def _git_show_optional(repo_root: Path, rev: str, path: str) -> str | None:
    proc = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=repo_root, capture_output=True, text=True, check=False)
    return proc.stdout if proc.returncode == 0 else None


def find_previous_stable_tag(repo_root: Path, head: str, exclude_tag: Version | None = None) -> Version:
    candidates: list[Version] = []
    for raw in _git(repo_root, "tag", "--merged", head, "--list", "v*").splitlines():
        try:
            ver = parse_version(raw)
        except ValueError:
            continue
        if ver.is_prerelease:
            continue
        # Exclude only the tag's own base X.Y.Z so newer stable tags merged into HEAD still anchor the previous release.
        if exclude_tag is not None and ver == Version(exclude_tag.major, exclude_tag.minor, exclude_tag.patch):
            continue
        candidates.append(ver)
    return max(candidates) if candidates else Version(0, 0, 0)


def is_latest_stable_tag(repo_root: Path, tag: Version) -> bool:
    """Return True only when tag is stable and not older than any other stable v* tag in git."""
    if tag.is_prerelease:
        return False
    for raw in _git(repo_root, "tag", "--list", "v*").splitlines():
        try:
            ver = parse_version(raw)
        except ValueError:
            continue
        if not ver.is_prerelease and (ver.major, ver.minor, ver.patch) > (tag.major, tag.minor, tag.patch):
            return False
    return True


def is_base_version_released(repo_root: Path, tag: Version) -> bool:
    """Return True when a stable v* tag with the same X.Y.Z as tag exists in git."""
    base = Version(tag.major, tag.minor, tag.patch)
    for raw in _git(repo_root, "tag", "--list", "v*").splitlines():
        try:
            ver = parse_version(raw)
        except ValueError:
            continue
        if ver == base:
            return True
    return False


def is_commit_on_release_branch(repo_root: Path, head: str, release_branch: str) -> bool:
    branches = _git(repo_root, "branch", "-a", "--contains", head).splitlines()
    normalized = {line.lstrip("* ").strip().split(" -> ", 1)[0] for line in branches}
    return bool(normalized & {release_branch, f"remotes/origin/{release_branch}", f"remotes/upstream/{release_branch}"})


def _github_token() -> str | None:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        return token
    proc = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, check=False)
    return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else None


def _github_get(url: str, token: str | None) -> object:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "inference-perf-release-version",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _parse_pr_json(raw: object) -> MergedPR | None:
    if not isinstance(raw, dict):
        return None
    number = raw.get("number")
    title = raw.get("title")
    raw_labels = raw.get("labels", [])
    if not isinstance(number, int) or not isinstance(title, str):
        return None
    labels: list[str] = []
    if isinstance(raw_labels, list):
        for item in raw_labels:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                labels.append(item["name"])
    return MergedPR(number=number, title=title, labels=tuple(sorted(labels)))


def _fetch_prs_for_commit(repo_slug: str, sha: str, token: str | None, seen_prs: set[int]) -> list[MergedPR]:
    try:
        assoc = _github_get(f"https://api.github.com/repos/{repo_slug}/commits/{sha}/pulls", token)
    except urllib.error.HTTPError as exc:
        if exc.code not in (404, 410, 422):
            raise
        return []
    found: list[MergedPR] = []
    if isinstance(assoc, list):
        for item in assoc:
            pr = _parse_pr_json(item)
            if pr and pr.number not in seen_prs:
                seen_prs.add(pr.number)
                found.append(pr)
    return found


def fetch_prs_for_range(
    repo_root: Path,
    repo_slug: str,
    previous_tag: Version,
    head: str,
    token: str | None,
) -> tuple[list[MergedPR], list[str]]:
    rev_range = f"{previous_tag.tag}..{head}" if previous_tag != Version(0, 0, 0) else head
    log_out = _git(repo_root, "log", "--first-parent", "--reverse", "--format=%H%x00%s", rev_range)
    pr_candidates: list[tuple[int, str, str]] = []
    seen_prs: set[int] = set()
    non_pr_commits: list[str] = []
    prs: list[MergedPR] = []

    def record_fallback(sha: str, subject: str) -> None:
        fallback = _fetch_prs_for_commit(repo_slug, sha, token, seen_prs)
        if fallback:
            prs.extend(fallback)
        else:
            non_pr_commits.append(f"{sha[:7]} ({subject})")

    for line in log_out.splitlines():
        if "\x00" not in line:
            continue
        sha, subject = line.split("\x00", 1)
        match = PR_NUMBER_RE.search(subject)
        if match:
            num = int(match.group(1))
            if num not in seen_prs:
                seen_prs.add(num)
                pr_candidates.append((num, sha, subject))
            continue
        record_fallback(sha, subject)

    for num, sha, subject in pr_candidates:
        try:
            raw = _github_get(f"https://api.github.com/repos/{repo_slug}/issues/{num}", token)
        except urllib.error.HTTPError as exc:
            if exc.code not in (404, 410):
                raise
            record_fallback(sha, subject)
            continue
        if not isinstance(raw, dict) or "pull_request" not in raw:
            record_fallback(sha, subject)
            continue
        pr = _parse_pr_json(raw)
        if pr:
            prs.append(pr)

    prs.sort(key=lambda item: item.number)
    return prs, non_pr_commits


def _evaluate_range(
    repo_root: Path,
    repo_slug: str,
    head: str,
    previous_tag_override: str | None = None,
    exclude_tag: Version | None = None,
) -> tuple[str, ReleaseEvaluation, PackagingDiff, int]:
    head_sha = _git(repo_root, "rev-parse", head).strip()
    previous = (
        parse_version(previous_tag_override)
        if previous_tag_override
        else find_previous_stable_tag(repo_root, head_sha, exclude_tag=exclude_tag)
    )
    prs, non_pr_commits = fetch_prs_for_range(repo_root, repo_slug, previous, head_sha, _github_token())
    old_pyproject = _git_show_optional(repo_root, previous.tag, PYPROJECT_PATH) if previous != Version(0, 0, 0) else None
    new_pyproject = _git_show_optional(repo_root, head_sha, PYPROJECT_PATH)
    pkg_diff = compute_packaging_diff(old_pyproject, new_pyproject)
    evaluation = evaluate_release(previous, prs, pkg_diff, non_pr_commits=non_pr_commits)
    return head_sha, evaluation, pkg_diff, len(prs)


def _cmd_plan(args: argparse.Namespace, repo_root: Path) -> int:
    _, ev, pkg_diff, pr_count = _evaluate_range(repo_root, args.repo, args.head, previous_tag_override=args.previous_tag)
    proposed = ev.proposed.tag if ev.proposed else "none"
    print(f"Previous tag: {ev.previous.tag}")
    print(f"Proposed tag: {proposed} (required bump: {ev.required_bump.value}, PRs: {pr_count})")
    for label, reasons in (("Major triggers", ev.major_reasons), ("Minor triggers", ev.minor_reasons)):
        if reasons:
            print(f"{label}:")
            for reason in reasons:
                print(f"  - {reason}")
    if pkg_diff.deps_changed:
        print("Changed runtime dependency pins:")
        for dep in pkg_diff.deps_changed:
            print(f"  - {dep}")
    if ev.unlabeled_prs:
        print("Unlabeled PRs:", ", ".join(f"#{n}" for n in ev.unlabeled_prs))
    if ev.multi_labeled_prs:
        print("Multi-labeled PRs:", ", ".join(f"#{n}" for n in ev.multi_labeled_prs))
    if ev.non_pr_commits:
        print("Non-PR commits:", ", ".join(ev.non_pr_commits))
    return 0


def _cmd_verify(args: argparse.Namespace, repo_root: Path) -> int:
    tag = parse_version(args.tag)
    head_sha, ev, _, pr_count = _evaluate_range(
        repo_root,
        args.repo,
        args.head,
        previous_tag_override=args.previous_tag,
        exclude_tag=tag,
    )
    pyproject_text = _git_show_optional(repo_root, head_sha, PYPROJECT_PATH)
    chart_text = _git_show_optional(repo_root, head_sha, CHART_PATH)
    if pyproject_text is None or chart_text is None:
        print(f"Missing {PYPROJECT_PATH} or {CHART_PATH} at {head_sha}", file=sys.stderr)
        return 1
    artifacts = parse_artifact_versions(pyproject_text, chart_text)
    on_release_branch = (
        is_commit_on_release_branch(repo_root, head_sha, tag.release_branch) if not tag.is_prerelease else False
    )
    errors = verify_tag(
        tag=tag,
        evaluation=ev,
        artifacts=artifacts,
        on_release_branch=on_release_branch,
        strict_labels=args.strict_labels,
        base_version_released=is_base_version_released(repo_root, tag) if tag.is_prerelease else False,
    )
    if ev.unlabeled_prs and not errors:
        print(f"WARNING: unlabeled PRs included in {tag.tag}: {', '.join(f'#{n}' for n in ev.unlabeled_prs)}", file=sys.stderr)
    if errors:
        print(f"Release verification failed for {tag.tag}:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    is_latest = is_latest_stable_tag(repo_root, tag)
    if args.github_output:
        lines = [
            f"is_prerelease={'true' if tag.is_prerelease else 'false'}",
            f"is_latest={'true' if is_latest else 'false'}",
            f"pep440_version={tag.pep440}",
            f"semver_version={tag.semver}",
        ]
        with Path(args.github_output).open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    print(
        f"Verified {tag.tag} against {ev.previous.tag} "
        f"(required={ev.required_bump.value}, prs={pr_count}, prerelease={tag.is_prerelease}, latest={is_latest})."
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute and verify semantic release versions.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan_p = subparsers.add_parser("plan", help="Compute required bump and proposed next tag for a git range.")
    plan_p.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "kubernetes-sigs/inference-perf"))
    plan_p.add_argument("--head", default="HEAD")
    plan_p.add_argument("--previous-tag", default=None)

    verify_p = subparsers.add_parser("verify", help="Verify a release tag before publishing artifacts.")
    verify_p.add_argument("--tag", required=True)
    verify_p.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "kubernetes-sigs/inference-perf"))
    verify_p.add_argument("--head", default="HEAD")
    verify_p.add_argument("--previous-tag", default=None)
    verify_p.add_argument("--strict-labels", action="store_true")
    verify_p.add_argument("--github-output", default=None)

    args = parser.parse_args(list(argv) if argv is not None else None)
    repo_root = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel").strip())
    if args.command == "plan":
        return _cmd_plan(args, repo_root)
    return _cmd_verify(args, repo_root)


if __name__ == "__main__":
    raise SystemExit(main())
