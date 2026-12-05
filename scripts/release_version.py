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
"""Compute, prepare, and verify semantic release versions for inference-perf.

Uses Python standard library modules only so CI release jobs can run without
installing project dependencies. All version bump and tag verification rules
follow docs/versioning.md.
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
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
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
CHANGELOG_CONFIG_PATH = ".github/changelog-config.json"

DRAFT_MARKER = "<!-- inference-perf-draft-release -->"
DRAFT_MARKER_RE = re.compile(r"<!--\s*inference-perf-draft-release(?::branch=[^\s>]+)?\s*-->")
DRAFT_BODY_MARKER = "<!-- inference-perf-draft-release:body -->"
DEFAULT_SUMMARY_PLACEHOLDERS: tuple[str, ...] = (
    "_Add a short summary of highlights and any measurement or behavior changes before cutting._",
    "_Merge the `pdm run prepare-release` version-bump PR before tagging so `verify-tag` passes._",
    "_Do not click Publish in the GitHub UI; merge `pdm run prepare-release` and push the tag with `git push` so `verify-tag` runs first._",
    "_Do not click Publish in the GitHub UI; trigger the Cut Release workflow (Actions -> Cut Release) to verify, tag, and publish._",
)

CRITICAL_URGENT_LABEL = "priority/critical-urgent"
REQUIRED_CI_WORKFLOWS: tuple[str, ...] = (
    "Python Linting and Type Checks",
    "Unit Tests",
    "Code Coverage",
    "E2E Test on change",
)

VERSION_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z][0-9A-Za-z.-]*))?$")
RELEASE_BRANCH_RE = re.compile(r"^release-v(\d+)\.(\d+)$")
PEP440_PRERELEASE_RE = re.compile(r"^(alpha|a|beta|b|rc)\.?(\d+)$", re.IGNORECASE)
PR_NUMBER_RE = re.compile(r"\(#(\d+)\)\s*$")
REQ_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+")
CHART_VERSION_RE = re.compile(r"^version:\s*[\"']?([^\"'\s#]+)[\"']?\s*$", re.MULTILINE)
CHART_APP_VERSION_RE = re.compile(r"^appVersion:\s*[\"']?([^\"'\s#]+)[\"']?\s*$", re.MULTILINE)
PYPROJECT_VERSION_RE = re.compile(r'^(version\s*=\s*")([^"]+)(")', re.MULTILINE)


class BumpLevel(Enum):
    NONE = "none"
    PATCH = "patch"
    MINOR = "minor"
    MAJOR = "major"


def _prerelease_key(prerelease: str) -> tuple[tuple[int, int, str], ...]:
    parts: list[tuple[int, int, str]] = []
    for ident in prerelease.split("."):
        if ident.isdigit():
            parts.append((0, int(ident), ""))
        else:
            parts.append((1, 0, ident))
    return tuple(parts)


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

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._sort_key() <= other._sort_key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._sort_key() > other._sort_key()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._sort_key() >= other._sort_key()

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
    author: str
    labels: tuple[str, ...]

    @property
    def kind_labels(self) -> tuple[str, ...]:
        return tuple(sorted(label for label in self.labels if label in ALLOWED_KIND_LABELS))


@dataclass(frozen=True)
class PackagingDiff:
    deps_added: tuple[str, ...] = ()
    deps_removed: tuple[str, ...] = ()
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
class ChangelogCategory:
    title: str
    labels: tuple[str, ...]


@dataclass(frozen=True)
class ChangelogConfig:
    categories: tuple[ChangelogCategory, ...]
    uncategorized_title: str = "Other Changes"


@dataclass(frozen=True)
class ArtifactVersions:
    pyproject_version: str
    chart_version: str
    chart_app_version: str


@dataclass(frozen=True)
class PlanResult:
    previous_tag: str
    head: str
    evaluation: ReleaseEvaluation
    prs: list[MergedPR] = field(default_factory=list)
    packaging_diff: PackagingDiff = field(default_factory=PackagingDiff)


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
    raw_deps = project.get("dependencies", [])
    deps: dict[str, str] = {}
    if isinstance(raw_deps, list):
        for item in raw_deps:
            if isinstance(item, str):
                deps[_normalize_pkg_name(item)] = item.strip()
    raw_scripts = project.get("scripts", {})
    scripts: dict[str, str] = {}
    if isinstance(raw_scripts, dict):
        for key, value in raw_scripts.items():
            if isinstance(key, str) and isinstance(value, str):
                scripts[key] = value
    return deps, scripts


def compute_packaging_diff(old_pyproject: str | None, new_pyproject: str | None) -> PackagingDiff:
    old_deps, old_scripts = _parse_pyproject_packaging(old_pyproject)
    new_deps, new_scripts = _parse_pyproject_packaging(new_pyproject)
    deps_added = tuple(new_deps[k] for k in sorted(new_deps.keys() - old_deps.keys()))
    deps_removed = tuple(old_deps[k] for k in sorted(old_deps.keys() - new_deps.keys()))
    deps_changed = tuple(
        f"{old_deps[k]} -> {new_deps[k]}" for k in sorted(old_deps.keys() & new_deps.keys()) if old_deps[k] != new_deps[k]
    )
    scripts_added = tuple(sorted(new_scripts.keys() - old_scripts.keys()))
    scripts_removed = tuple(sorted(old_scripts.keys() - new_scripts.keys()))
    return PackagingDiff(
        deps_added=deps_added,
        deps_removed=deps_removed,
        deps_changed=deps_changed,
        scripts_added=scripts_added,
        scripts_removed=scripts_removed,
    )


def has_dynamic_version(pyproject_text: str) -> bool:
    """Return True when pyproject.toml derives [project].version dynamically (e.g. via setuptools-scm)."""
    pyproject_data = tomllib.loads(pyproject_text)
    project = pyproject_data.get("project")
    if not isinstance(project, dict):
        return False
    dynamic = project.get("dynamic")
    return isinstance(dynamic, list) and "version" in dynamic and "version" not in project


def parse_artifact_versions(pyproject_text: str, chart_text: str) -> ArtifactVersions:
    pyproject_data = tomllib.loads(pyproject_text)
    project = pyproject_data.get("project")
    if not isinstance(project, dict) or not isinstance(project.get("version"), str):
        raise ValueError(f"{PYPROJECT_PATH} is missing [project].version")
    pyproject_version = project["version"].strip()

    chart_ver_match = CHART_VERSION_RE.search(chart_text)
    chart_app_match = CHART_APP_VERSION_RE.search(chart_text)
    if not chart_ver_match or not chart_app_match:
        raise ValueError(f"{CHART_PATH} must define both version and appVersion")
    return ArtifactVersions(
        pyproject_version=pyproject_version,
        chart_version=chart_ver_match.group(1),
        chart_app_version=chart_app_match.group(1),
    )


def update_release_artifact_texts(pyproject_text: str, chart_text: str, version: Version) -> tuple[str, str]:
    new_pyproject, n_py = PYPROJECT_VERSION_RE.subn(rf"\g<1>{version.pep440}\g<3>", pyproject_text, count=1)
    if n_py != 1:
        raise ValueError(f"Could not update version in {PYPROJECT_PATH}")
    new_chart, n_cv = CHART_VERSION_RE.subn(f"version: {version.semver}", chart_text, count=1)
    new_chart, n_av = CHART_APP_VERSION_RE.subn(f'appVersion: "{version.tag}"', new_chart, count=1)
    if n_cv != 1 or n_av != 1:
        raise ValueError(f"Could not update version and appVersion in {CHART_PATH}")
    return new_pyproject, new_chart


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
    else:
        if major_reasons:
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
    if tag == previous.bump(BumpLevel.PATCH):
        return BumpLevel.PATCH
    if tag == previous.bump(BumpLevel.MINOR):
        return BumpLevel.MINOR
    if tag == previous.bump(BumpLevel.MAJOR):
        return BumpLevel.MAJOR
    return None


def verify_tag(
    tag: Version,
    evaluation: ReleaseEvaluation,
    artifacts: ArtifactVersions | None,
    on_release_branch: bool,
    strict_labels: bool = False,
) -> list[str]:
    """Validate a candidate release tag against optional static artifact versions, SemVer progression, and PR metadata."""
    errors: list[str] = []

    if artifacts is not None:
        if artifacts.pyproject_version != tag.pep440:
            errors.append(
                f"{PYPROJECT_PATH} version is {artifacts.pyproject_version!r}, expected {tag.pep440!r} for tag {tag.tag}."
            )
        if artifacts.chart_version != tag.semver:
            errors.append(f"{CHART_PATH} version is {artifacts.chart_version!r}, expected {tag.semver!r} for tag {tag.tag}.")
        if artifacts.chart_app_version != tag.tag:
            errors.append(
                f"{CHART_PATH} appVersion is {artifacts.chart_app_version!r}, expected {tag.tag!r} for tag {tag.tag}."
            )

    if tag.is_prerelease:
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

    bump_rank = {BumpLevel.NONE: 0, BumpLevel.PATCH: 1, BumpLevel.MINOR: 2, BumpLevel.MAJOR: 3}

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

    if evaluation.multi_labeled_prs:
        nums = ", ".join(f"#{n}" for n in evaluation.multi_labeled_prs)
        errors.append(f"PRs with multiple kind/* labels must be resolved to one kind/* label: {nums}.")

    if strict_labels and evaluation.unlabeled_prs and actual_bump != BumpLevel.PATCH:
        nums = ", ".join(f"#{n}" for n in evaluation.unlabeled_prs)
        errors.append(f"Unlabeled PRs found with --strict-labels enabled: {nums}.")

    if bump_rank[actual_bump] < bump_rank[evaluation.required_bump]:
        reasons = list(evaluation.major_reasons if evaluation.required_bump == BumpLevel.MAJOR else ())
        if evaluation.required_bump in (BumpLevel.MINOR, BumpLevel.MAJOR):
            reasons.extend(evaluation.minor_reasons)
        sample = "; ".join(reasons[:8])
        more = f" (+{len(reasons) - 8} more)" if len(reasons) > 8 else ""
        expected_tag = evaluation.previous.bump(evaluation.required_bump).tag
        errors.append(
            f"Tag {tag.tag} ({actual_bump.value}) under-bumps required {evaluation.required_bump.value} "
            f"version {expected_tag}. Triggering changes: {sample}{more}."
        )

    return errors


def load_changelog_config(path: Path) -> ChangelogConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a JSON object")
    raw_cats = raw.get("categories", [])
    categories: list[ChangelogCategory] = []
    if isinstance(raw_cats, list):
        for entry in raw_cats:
            if not isinstance(entry, dict):
                continue
            title = entry.get("title")
            labels = entry.get("labels")
            if isinstance(title, str) and isinstance(labels, list):
                str_labels = tuple(lbl for lbl in labels if isinstance(lbl, str))
                categories.append(ChangelogCategory(title=title, labels=str_labels))
    uncat = raw.get("uncategorized_label")
    uncat_title = uncat if isinstance(uncat, str) and uncat.strip() else "Other Changes"
    return ChangelogConfig(categories=tuple(categories), uncategorized_title=uncat_title)


def render_changelog(prs: Sequence[MergedPR], config: ChangelogConfig) -> str:
    buckets: dict[str, list[MergedPR]] = {cat.title: [] for cat in config.categories}
    uncategorized: list[MergedPR] = []

    for pr in prs:
        matched = False
        pr_labels = set(pr.labels)
        for cat in config.categories:
            if pr_labels.intersection(cat.labels):
                buckets[cat.title].append(pr)
                matched = True
                break
        if not matched:
            uncategorized.append(pr)

    sections: list[str] = []
    for cat in config.categories:
        items = buckets[cat.title]
        if not items:
            continue
        heading = cat.title if cat.title.startswith("#") else f"### {cat.title}"
        lines = [heading, ""]
        lines.extend(f"- {pr.title} (#{pr.number}) (@{pr.author})" for pr in items)
        sections.append("\n".join(lines))

    if uncategorized:
        heading = (
            config.uncategorized_title if config.uncategorized_title.startswith("#") else f"### {config.uncategorized_title}"
        )
        lines = [heading, ""]
        lines.extend(f"- {pr.title} (#{pr.number}) (@{pr.author})" for pr in uncategorized)
        sections.append("\n".join(lines))

    return "\n\n".join(sections) if sections else "_No pull requests since previous release._"


def resolve_draft_tag(evaluation: ReleaseEvaluation, target_branch: str = "main") -> Version | None:
    """Resolve the Draft Release tag for target_branch (main never proposes a patch tag)."""
    if evaluation.proposed is None:
        return None
    if target_branch == "main" and evaluation.required_bump == BumpLevel.PATCH:
        return evaluation.previous.bump(BumpLevel.MINOR)
    return evaluation.proposed


def render_draft_body(plan: PlanResult, config: ChangelogConfig, target_branch: str | None = None) -> str:
    ev = plan.evaluation
    if target_branch == "main" and ev.required_bump == BumpLevel.PATCH and ev.proposed is not None:
        main_tag = ev.previous.bump(BumpLevel.MINOR)
        proposed_line = (
            f"- **Proposed next release from `main`:** `{main_tag.tag}` "
            f"(commits only require `patch`; cut `{ev.proposed.tag}` from `{ev.previous.release_branch}`, "
            f"or cut `{main_tag.tag}` from `main`)"
        )
    else:
        proposed = ev.proposed.tag if ev.proposed else f"{ev.previous.tag} (no user-facing bump yet)"
        proposed_line = f"- **Proposed next version:** `{proposed}` (`{ev.required_bump.value}`)"
    lines = [
        "## Release Plan (auto-generated)",
        "",
        f"- **Previous release:** `{ev.previous.tag}`",
        proposed_line,
        f"- **Commits inspected:** `{ev.previous.tag}..{plan.head[:7]}` ({len(plan.prs)} PRs)",
    ]
    if ev.major_reasons:
        lines.append(f"- **Breaking triggers ({len(ev.major_reasons)}):** " + "; ".join(ev.major_reasons[:5]))
    if ev.minor_reasons:
        lines.append(f"- **Minor triggers ({len(ev.minor_reasons)}):** " + "; ".join(ev.minor_reasons[:5]))
    if ev.patch_reasons:
        lines.append(f"- **Bug fixes:** {len(ev.patch_reasons)}")
    if plan.packaging_diff.deps_changed:
        changed = "; ".join(plan.packaging_diff.deps_changed[:5])
        more = f" (+{len(plan.packaging_diff.deps_changed) - 5} more)" if len(plan.packaging_diff.deps_changed) > 5 else ""
        lines.append(f"- **Runtime dependency pin changes (informational):** {changed}{more}")
    if ev.unlabeled_prs:
        nums = ", ".join(f"#{n}" for n in ev.unlabeled_prs)
        lines.append(f"- **Warning (unlabeled PRs missing `kind/*`):** {nums}")
    if ev.multi_labeled_prs:
        nums = ", ".join(f"#{n}" for n in ev.multi_labeled_prs)
        lines.append(f"- **Warning (multiple `kind/*` labels):** {nums}")
    if ev.non_pr_commits:
        shas = ", ".join(ev.non_pr_commits[:5])
        lines.append(f"- **Warning (commits without a linked PR):** {shas}")

    lines.extend(["", "## What's Changed", "", render_changelog(plan.prs, config)])
    return "\n".join(lines) + "\n"


def draft_marker_for_branch(target_branch: str) -> str:
    return f"<!-- inference-perf-draft-release:branch={target_branch} -->"


def is_managed_draft_for_branch(body: str, target_branch: str) -> bool:
    branch_marker = draft_marker_for_branch(target_branch)
    if branch_marker in body:
        return True
    return target_branch == "main" and DRAFT_MARKER in body


def is_allowed_release_branch(branch: str) -> bool:
    return branch == "main" or bool(RELEASE_BRANCH_RE.match(branch))


def resolve_cut_target(
    branch: str,
    evaluation: ReleaseEvaluation,
    version_override: str | None = None,
) -> tuple[Version | None, list[str]]:
    """Resolve and validate the target tag for cutting from branch (main or release-vX.Y)."""
    if not is_allowed_release_branch(branch):
        return None, [f"Refusing to cut from unsupported branch {branch!r} (expected 'main' or 'release-vX.Y')."]
    if version_override:
        try:
            return parse_version(version_override), []
        except ValueError as exc:
            return None, [str(exc)]
    target = resolve_draft_tag(evaluation, target_branch=branch)
    if target is None:
        return None, [f"No user-facing changes since {evaluation.previous.tag}. Pass --version X.Y.Z to force a release cut."]
    return target, []


def merge_draft_body(existing_body: str | None, generated_section: str, target_branch: str = "main") -> str:
    """Preserve any human-written text above DRAFT_BODY_MARKER while replacing the auto-generated section."""
    marker = draft_marker_for_branch(target_branch)
    default_header = f"{marker}\n\n## Summary\n\n{DEFAULT_SUMMARY_PLACEHOLDERS[0]}\n{DEFAULT_SUMMARY_PLACEHOLDERS[3]}\n\n"
    if existing_body and DRAFT_BODY_MARKER in existing_body:
        header = existing_body.split(DRAFT_BODY_MARKER, 1)[0]
        header = DRAFT_MARKER_RE.sub("", header).lstrip()
        header = f"{marker}\n\n{header}"
    else:
        header = default_header
    return f"{header.rstrip()}\n\n{DRAFT_BODY_MARKER}\n\n{generated_section.lstrip()}"


def extract_draft_summary(existing_body: str | None) -> str:
    """Extract human-written summary text above DRAFT_BODY_MARKER, ignoring untouched placeholders."""
    if not existing_body or DRAFT_BODY_MARKER not in existing_body:
        return ""
    header = DRAFT_MARKER_RE.sub("", existing_body.split(DRAFT_BODY_MARKER, 1)[0])
    cleaned_lines = [line for line in header.splitlines() if line.strip() not in DEFAULT_SUMMARY_PLACEHOLDERS]
    meaningful = [line.strip() for line in cleaned_lines if line.strip() and line.strip() != "## Summary"]
    if not meaningful:
        return ""
    return "\n".join(cleaned_lines).strip()


def render_release_body(tag: Version, changelog: str, contributors: str, summary: str = "") -> str:
    """Render the published GitHub Release body, prepending any human-written draft summary."""
    parts: list[str] = [f"# {tag.tag}"]
    if summary.strip():
        parts.append(summary.strip())
    parts.extend(
        [
            f"## What's Changed\n{changelog.strip()}",
            f"## Docker Image\n\n`quay.io/inference-perf/inference-perf:{tag.tag}`",
            f"## Python Package\n\n`pip install inference-perf=={tag.pep440}`",
            f"## Helm Chart\n\n`helm install inference-perf oci://quay.io/inference-perf/charts/inference-perf --version {tag.semver}`",
            f"## Contributors\n\n{contributors.strip()}",
        ]
    )
    return "\n\n".join(parts) + "\n"


# --- Git & GitHub helpers (IO boundary) ---


def _git(repo_root: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=repo_root, check=True, capture_output=True, text=True)
    return proc.stdout


def _git_show_optional(repo_root: Path, rev: str, path: str) -> str | None:
    proc = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=repo_root, capture_output=True, text=True, check=False)
    return proc.stdout if proc.returncode == 0 else None


def find_previous_stable_tag(repo_root: Path, head: str, exclude_tag: Version | None = None) -> Version:
    raw_tags = _git(repo_root, "tag", "--merged", head, "--list", "v*").splitlines()
    candidates: list[Version] = []
    for raw in raw_tags:
        try:
            ver = parse_version(raw)
        except ValueError:
            continue
        if ver.is_prerelease:
            continue
        if exclude_tag is not None and ver >= Version(exclude_tag.major, exclude_tag.minor, exclude_tag.patch):
            continue
        candidates.append(ver)
    return max(candidates) if candidates else Version(0, 0, 0)


def is_latest_stable_tag(repo_root: Path, tag: Version) -> bool:
    """Return True only when tag is stable and not older than any other stable v* tag in git."""
    if tag.is_prerelease:
        return False
    raw_tags = _git(repo_root, "tag", "--list", "v*").splitlines()
    for raw in raw_tags:
        try:
            ver = parse_version(raw)
        except ValueError:
            continue
        if ver.is_prerelease:
            continue
        if (ver.major, ver.minor, ver.patch) > (tag.major, tag.minor, tag.patch):
            return False
    return True


def is_commit_on_release_branch(repo_root: Path, head: str, release_branch: str) -> bool:
    branches = _git(repo_root, "branch", "-a", "--contains", head).splitlines()
    normalized = {line.lstrip("* ").strip().split(" -> ", 1)[0] for line in branches}
    accepted = {
        release_branch,
        f"remotes/origin/{release_branch}",
        f"remotes/upstream/{release_branch}",
    }
    return bool(normalized & accepted)


def _github_token() -> str | None:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        return token
    proc = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, check=False)
    return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else None


def _github_request(
    url: str,
    token: str | None,
    method: str = "GET",
    payload: Mapping[str, object] | None = None,
) -> object:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "inference-perf-release-version",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _parse_pr_json(raw: object) -> MergedPR | None:
    if not isinstance(raw, dict):
        return None
    number = raw.get("number")
    title = raw.get("title")
    user = raw.get("user")
    raw_labels = raw.get("labels", [])
    if not isinstance(number, int) or not isinstance(title, str):
        return None
    login = user.get("login") if isinstance(user, dict) else None
    author = login if isinstance(login, str) else "unknown"
    labels: list[str] = []
    if isinstance(raw_labels, list):
        for item in raw_labels:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                labels.append(item["name"])
    return MergedPR(number=number, title=title, author=author, labels=tuple(sorted(labels)))


def _fetch_prs_for_commit(
    repo_slug: str,
    sha: str,
    token: str | None,
    seen_prs: set[int],
) -> list[MergedPR]:
    found: list[MergedPR] = []
    try:
        assoc = _github_request(f"https://api.github.com/repos/{repo_slug}/commits/{sha}/pulls", token)
    except urllib.error.HTTPError as exc:
        if exc.code not in (404, 410, 422):
            raise
        return found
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
        fallback = _fetch_prs_for_commit(repo_slug, sha, token, seen_prs)
        if fallback:
            prs.extend(fallback)
        else:
            non_pr_commits.append(f"{sha[:7]} ({subject})")

    for num, sha, subject in pr_candidates:
        try:
            raw = _github_request(f"https://api.github.com/repos/{repo_slug}/issues/{num}", token)
        except urllib.error.HTTPError as exc:
            if exc.code not in (404, 410):
                raise
            # A PR referenced in a commit title can return 404 or 410 if deleted or spam-removed after merge.
            fallback = _fetch_prs_for_commit(repo_slug, sha, token, seen_prs)
            if fallback:
                prs.extend(fallback)
            else:
                non_pr_commits.append(f"{sha[:7]} ({subject})")
            continue
        if not isinstance(raw, dict) or "pull_request" not in raw:
            # The commit title referenced a plain issue rather than a pull request; resolve via commit SHA instead.
            fallback = _fetch_prs_for_commit(repo_slug, sha, token, seen_prs)
            if fallback:
                prs.extend(fallback)
            else:
                non_pr_commits.append(f"{sha[:7]} ({subject})")
            continue
        pr = _parse_pr_json(raw)
        if pr:
            prs.append(pr)

    prs.sort(key=lambda item: item.number)
    return prs, non_pr_commits


def build_plan(
    repo_root: Path,
    repo_slug: str,
    head: str,
    previous_tag_override: str | None = None,
    exclude_tag: Version | None = None,
) -> PlanResult:
    head_sha = _git(repo_root, "rev-parse", head).strip()
    previous = (
        parse_version(previous_tag_override)
        if previous_tag_override
        else find_previous_stable_tag(repo_root, head_sha, exclude_tag=exclude_tag)
    )
    token = _github_token()
    prs, non_pr_commits = fetch_prs_for_range(repo_root, repo_slug, previous, head_sha, token)
    old_pyproject = _git_show_optional(repo_root, previous.tag, PYPROJECT_PATH) if previous != Version(0, 0, 0) else None
    new_pyproject = _git_show_optional(repo_root, head_sha, PYPROJECT_PATH)
    pkg_diff = compute_packaging_diff(old_pyproject, new_pyproject)
    evaluation = evaluate_release(previous, prs, pkg_diff, non_pr_commits=non_pr_commits)
    return PlanResult(
        previous_tag=previous.tag,
        head=head_sha,
        evaluation=evaluation,
        prs=prs,
        packaging_diff=pkg_diff,
    )


def fetch_draft_summary(repo_slug: str, tag: Version, token: str | None) -> str:
    """Fetch any human-written summary from the managed Draft Release matching tag."""
    if not token:
        return ""
    releases = _github_request(f"https://api.github.com/repos/{repo_slug}/releases?per_page=30", token)
    if not isinstance(releases, list):
        return ""
    for item in releases:
        if not isinstance(item, dict) or not item.get("draft"):
            continue
        if item.get("tag_name") != tag.tag:
            continue
        body = item.get("body")
        if isinstance(body, str) and DRAFT_MARKER_RE.search(body):
            return extract_draft_summary(body)
    return ""


def check_ci_green(
    repo_slug: str,
    head_sha: str,
    token: str | None,
    required_workflows: Sequence[str] = REQUIRED_CI_WORKFLOWS,
) -> list[str]:
    """Verify the latest GitHub Actions run for every required workflow on head_sha succeeded."""
    raw = _github_request(
        f"https://api.github.com/repos/{repo_slug}/actions/runs?head_sha={head_sha}&per_page=100",
        token,
    )
    runs = raw.get("workflow_runs") if isinstance(raw, dict) else None
    latest_by_name: dict[str, tuple[int, str, str | None]] = {}
    if isinstance(runs, list):
        for item in runs:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            run_id = item.get("id")
            status = item.get("status")
            conclusion = item.get("conclusion")
            if not isinstance(name, str) or not isinstance(run_id, int) or not isinstance(status, str):
                continue
            prev = latest_by_name.get(name)
            if prev is None or run_id > prev[0]:
                latest_by_name[name] = (run_id, status, conclusion if isinstance(conclusion, str) else None)

    errors: list[str] = []
    for workflow in required_workflows:
        entry = latest_by_name.get(workflow)
        if entry is None:
            errors.append(f"Required CI workflow {workflow!r} has no run on commit {head_sha[:7]}.")
            continue
        _, status, conclusion = entry
        if status != "completed" or conclusion != "success":
            errors.append(
                f"Required CI workflow {workflow!r} is not green on commit {head_sha[:7]} "
                f"(status={status!r}, conclusion={conclusion!r})."
            )
    return errors


def check_no_critical_bugs(repo_slug: str, token: str | None) -> list[str]:
    """Block cutting a release while any open priority/critical-urgent issue exists."""
    raw = _github_request(
        f"https://api.github.com/repos/{repo_slug}/issues?state=open&labels=priority%2Fcritical-urgent&per_page=30",
        token,
    )
    if not isinstance(raw, list):
        return []
    blockers: list[str] = []
    for item in raw:
        if not isinstance(item, dict) or "pull_request" in item:
            continue
        num = item.get("number")
        title = item.get("title")
        if isinstance(num, int) and isinstance(title, str):
            blockers.append(f"#{num} ({title})")
    if not blockers:
        return []
    return [f"Open {CRITICAL_URGENT_LABEL} issues block cutting a release: " + "; ".join(blockers[:5])]


def sync_draft_release(
    repo_slug: str,
    plan: PlanResult,
    config: ChangelogConfig,
    token: str,
    target_branch: str = "main",
) -> str:
    ev = plan.evaluation
    draft_tag = resolve_draft_tag(ev, target_branch=target_branch)
    if draft_tag is None:
        return "No user-facing changes since previous tag; skipped Draft GitHub Release update."

    releases = _github_request(f"https://api.github.com/repos/{repo_slug}/releases?per_page=30", token)
    existing_id: int | None = None
    existing_body: str | None = None
    if isinstance(releases, list):
        for item in releases:
            if not isinstance(item, dict) or not item.get("draft"):
                continue
            body = item.get("body")
            rel_id = item.get("id")
            if isinstance(body, str) and is_managed_draft_for_branch(body, target_branch) and isinstance(rel_id, int):
                existing_id = rel_id
                existing_body = body
                break

    generated = render_draft_body(plan, config, target_branch=target_branch)
    body_text = merge_draft_body(existing_body, generated, target_branch=target_branch)
    payload: dict[str, object] = {
        "tag_name": draft_tag.tag,
        "target_commitish": target_branch,
        "name": draft_tag.tag,
        "body": body_text,
        "draft": True,
        "prerelease": draft_tag.is_prerelease,
    }
    if existing_id is not None:
        resp = _github_request(
            f"https://api.github.com/repos/{repo_slug}/releases/{existing_id}",
            token,
            method="PATCH",
            payload=payload,
        )
        action = "Updated"
    else:
        resp = _github_request(
            f"https://api.github.com/repos/{repo_slug}/releases",
            token,
            method="POST",
            payload=payload,
        )
        action = "Created"
    html_url = resp.get("html_url") if isinstance(resp, dict) and isinstance(resp.get("html_url"), str) else ""
    return f"{action} draft release {draft_tag.tag}: {html_url}"


def _cmd_plan(args: argparse.Namespace, repo_root: Path) -> int:
    plan = build_plan(repo_root, args.repo, args.head, previous_tag_override=args.previous_tag)
    config = load_changelog_config(repo_root / CHANGELOG_CONFIG_PATH)
    if args.sync_draft:
        token = _github_token()
        if not token:
            print("GITHUB_TOKEN is required for --sync-draft", file=sys.stderr)
            return 2
        print(sync_draft_release(args.repo, plan, config, token, target_branch=args.target_branch))
        return 0
    if args.json:
        ev = plan.evaluation
        out: dict[str, object] = {
            "previous_tag": plan.previous_tag,
            "head": plan.head,
            "required_bump": ev.required_bump.value,
            "proposed_tag": ev.proposed.tag if ev.proposed else None,
            "major_reasons": list(ev.major_reasons),
            "minor_reasons": list(ev.minor_reasons),
            "patch_count": len(ev.patch_reasons),
            "unlabeled_prs": list(ev.unlabeled_prs),
            "multi_labeled_prs": list(ev.multi_labeled_prs),
            "non_pr_commits": list(ev.non_pr_commits),
            "packaging_diff": asdict(plan.packaging_diff),
        }
        print(json.dumps(out, indent=2))
    else:
        print(render_draft_body(plan, config, target_branch=args.target_branch))
    return 0


def _cmd_verify(args: argparse.Namespace, repo_root: Path) -> int:
    tag = parse_version(args.tag)
    head_sha = _git(repo_root, "rev-parse", args.head).strip()
    plan = build_plan(
        repo_root,
        args.repo,
        head_sha,
        previous_tag_override=args.previous_tag,
        exclude_tag=tag,
    )
    pyproject_text = _git_show_optional(repo_root, head_sha, PYPROJECT_PATH)
    if pyproject_text is None:
        print(f"Missing {PYPROJECT_PATH} at {head_sha}", file=sys.stderr)
        return 1
    if has_dynamic_version(pyproject_text):
        artifacts: ArtifactVersions | None = None
    else:
        chart_text = _git_show_optional(repo_root, head_sha, CHART_PATH)
        if chart_text is None:
            print(f"Missing {CHART_PATH} at {head_sha}", file=sys.stderr)
            return 1
        artifacts = parse_artifact_versions(pyproject_text, chart_text)
    on_release_branch = (
        is_commit_on_release_branch(repo_root, head_sha, tag.release_branch) if not tag.is_prerelease else False
    )
    errors = verify_tag(
        tag=tag,
        evaluation=plan.evaluation,
        artifacts=artifacts,
        on_release_branch=on_release_branch,
        strict_labels=args.strict_labels,
    )
    if plan.evaluation.unlabeled_prs and not errors:
        nums = ", ".join(f"#{n}" for n in plan.evaluation.unlabeled_prs)
        print(f"WARNING: unlabeled PRs included in {tag.tag}: {nums}", file=sys.stderr)
    if errors:
        print(f"Release verification failed for {tag.tag}:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    is_latest = is_latest_stable_tag(repo_root, tag)
    if args.github_output:
        output_lines = [
            f"is_prerelease={'true' if tag.is_prerelease else 'false'}",
            f"is_latest={'true' if is_latest else 'false'}",
            f"pep440_version={tag.pep440}",
            f"semver_version={tag.semver}",
        ]
        with Path(args.github_output).open("a", encoding="utf-8") as fh:
            fh.write("\n".join(output_lines) + "\n")
    print(
        f"Verified {tag.tag} against {plan.previous_tag} "
        f"(required={plan.evaluation.required_bump.value}, prs={len(plan.prs)}, "
        f"prerelease={tag.is_prerelease}, latest={is_latest})."
    )
    return 0


def _cmd_check_ready(args: argparse.Namespace, repo_root: Path) -> int:
    head_sha = _git(repo_root, "rev-parse", args.head).strip()
    plan = build_plan(repo_root, args.repo, head_sha, previous_tag_override=args.previous_tag)
    target, errors = resolve_cut_target(args.branch, plan.evaluation, version_override=args.version)
    if target is None:
        print(f"Cannot cut release from {args.branch}:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    pyproject_text = _git_show_optional(repo_root, head_sha, PYPROJECT_PATH)
    if pyproject_text is None:
        print(f"Missing {PYPROJECT_PATH} at {head_sha}", file=sys.stderr)
        return 1
    if has_dynamic_version(pyproject_text):
        artifacts: ArtifactVersions | None = None
    else:
        chart_text = _git_show_optional(repo_root, head_sha, CHART_PATH)
        if chart_text is None:
            print(f"Missing {CHART_PATH} at {head_sha}", file=sys.stderr)
            return 1
        artifacts = parse_artifact_versions(pyproject_text, chart_text)

    on_release_branch = not target.is_prerelease and args.branch == target.release_branch
    errors.extend(
        verify_tag(
            tag=target,
            evaluation=plan.evaluation,
            artifacts=artifacts,
            on_release_branch=on_release_branch,
            strict_labels=args.strict_labels,
        )
    )
    token = _github_token()
    errors.extend(check_no_critical_bugs(args.repo, token))
    if not args.skip_ci_check:
        errors.extend(check_ci_green(args.repo, head_sha, token))

    if errors:
        print(f"Release readiness check failed for {target.tag} on {args.branch}:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    create_release_branch = args.branch == "main" and not target.is_prerelease and target.patch == 0
    if args.github_output:
        output_lines = [
            f"head_sha={head_sha}",
            f"target_tag={target.tag}",
            f"pep440_version={target.pep440}",
            f"semver_version={target.semver}",
            f"is_prerelease={'true' if target.is_prerelease else 'false'}",
            f"create_release_branch={'true' if create_release_branch else 'false'}",
            f"release_branch={target.release_branch}",
        ]
        with Path(args.github_output).open("a", encoding="utf-8") as fh:
            fh.write("\n".join(output_lines) + "\n")
    print(
        f"Ready to cut {target.tag} from {args.branch} ({head_sha[:7]}) against {plan.previous_tag} "
        f"(create_release_branch={create_release_branch}, prs={len(plan.prs)})."
    )
    return 0


def _cmd_render_release_body(args: argparse.Namespace) -> int:
    tag = parse_version(args.tag)
    changelog = os.environ.get("RELEASE_CHANGELOG", "")
    contributors = os.environ.get("RELEASE_CONTRIBUTORS", "")
    summary = fetch_draft_summary(args.repo, tag, _github_token())
    body = render_release_body(tag, changelog, contributors, summary=summary)
    if args.output:
        Path(args.output).write_text(body, encoding="utf-8")
    else:
        print(body, end="")
    return 0


def _cmd_prepare(args: argparse.Namespace, repo_root: Path) -> int:
    plan = build_plan(repo_root, args.repo, args.head, previous_tag_override=args.previous_tag)
    ev = plan.evaluation
    if args.version:
        target = parse_version(args.version)
    elif ev.proposed is not None:
        target = ev.proposed
    else:
        print(f"No user-facing changes since {plan.previous_tag}. Pass --version X.Y.Z to force a bump.", file=sys.stderr)
        return 1

    # Validate the target version against SemVer, branch, and under-bump rules before editing files.
    simulated_artifacts = ArtifactVersions(target.pep440, target.semver, target.tag)
    on_release_branch = (
        is_commit_on_release_branch(repo_root, plan.head, target.release_branch) if not target.is_prerelease else False
    )
    errors = verify_tag(target, ev, simulated_artifacts, on_release_branch=on_release_branch)
    if errors:
        print(f"Cannot prepare release {target.tag}:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        if target.patch > 0 and not on_release_branch:
            next_minor = ev.previous.bump(BumpLevel.MINOR).semver
            print(
                f"Hint: cherry-pick bug fixes onto {target.release_branch} before running prepare-release, "
                f"or pass --version {next_minor} to prepare a minor release from main.",
                file=sys.stderr,
            )
        return 1

    config = load_changelog_config(repo_root / CHANGELOG_CONFIG_PATH)
    pr_body = (
        f"Bumps `{PYPROJECT_PATH}` and `{CHART_PATH}` to `{target.tag}` ahead of tagging.\n\n"
        f"{render_draft_body(plan, config)}\n"
        "/kind cleanup\n"
    )
    if args.dry_run:
        print(f"[dry-run] Would bump {PYPROJECT_PATH} and {CHART_PATH} to {target.tag}\n")
        print(pr_body)
        return 0

    status = _git(repo_root, "status", "--porcelain").strip()
    if status:
        print("Working tree is not clean. Commit or stash changes before running prepare-release.", file=sys.stderr)
        return 1

    pyproject_file = repo_root / PYPROJECT_PATH
    chart_file = repo_root / CHART_PATH
    new_pyproject, new_chart = update_release_artifact_texts(
        pyproject_file.read_text(encoding="utf-8"),
        chart_file.read_text(encoding="utf-8"),
        target,
    )
    pyproject_file.write_text(new_pyproject, encoding="utf-8")
    chart_file.write_text(new_chart, encoding="utf-8")
    print(f"Updated {PYPROJECT_PATH} and {CHART_PATH} to {target.tag}.")
    print("Suggested PR body:\n")
    print(pr_body)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute, prepare, and verify inference-perf release versions.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Compute the next version and changelog since the previous release tag.")
    p_plan.add_argument("--repo", default="kubernetes-sigs/inference-perf", help="GitHub repository owner/name")
    p_plan.add_argument("--head", default="HEAD", help="Git revision to inspect (default: HEAD)")
    p_plan.add_argument("--previous-tag", help="Override the previous release tag instead of auto-detecting")
    p_plan.add_argument("--target-branch", default="main", help="Target branch for draft release planning (default: main)")
    p_plan.add_argument("--json", action="store_true", help="Output plan as JSON")
    p_plan.add_argument("--sync-draft", action="store_true", help="Create or update the Draft GitHub Release")

    p_verify = sub.add_parser("verify", help="Verify a release tag against artifacts, branch rules, and PR labels.")
    p_verify.add_argument("--tag", required=True, help="Candidate release tag (e.g., v0.8.0)")
    p_verify.add_argument("--repo", default="kubernetes-sigs/inference-perf", help="GitHub repository owner/name")
    p_verify.add_argument("--head", default="HEAD", help="Git revision for the tag commit (default: HEAD)")
    p_verify.add_argument("--previous-tag", help="Override the previous release tag instead of auto-detecting")
    p_verify.add_argument(
        "--strict-labels",
        action="store_true",
        help="Fail on unlabeled PRs even on minor or major tags (patch tags always fail on unlabeled PRs)",
    )
    p_verify.add_argument(
        "--github-output",
        help="Optional GitHub Actions GITHUB_OUTPUT file path to write release metadata outputs",
    )

    p_ready = sub.add_parser(
        "check-ready",
        help="Verify CI status, critical bugs, SemVer, and branch rules ahead of an automated release cut.",
    )
    p_ready.add_argument("--branch", default="main", help="Branch to cut from (main or release-vX.Y)")
    p_ready.add_argument("--version", help="Optional explicit version override (e.g., 1.0.0 or 1.0.0-rc.1)")
    p_ready.add_argument("--repo", default="kubernetes-sigs/inference-perf", help="GitHub repository owner/name")
    p_ready.add_argument("--head", default="HEAD", help="Git revision to cut (default: HEAD)")
    p_ready.add_argument("--previous-tag", help="Override the previous release tag instead of auto-detecting")
    p_ready.add_argument("--strict-labels", action="store_true", help="Fail on unlabeled PRs even on minor or major cuts")
    p_ready.add_argument("--skip-ci-check", action="store_true", help="Skip verifying required CI workflow runs")
    p_ready.add_argument("--github-output", help="Optional GitHub Actions GITHUB_OUTPUT file path")

    p_render = sub.add_parser(
        "render-release-body",
        help="Render the published GitHub Release body while preserving any human-written Draft Release summary.",
    )
    p_render.add_argument("--tag", required=True, help="Release tag (e.g., v0.8.0 or v1.0.0-rc.1)")
    p_render.add_argument("--repo", default="kubernetes-sigs/inference-perf", help="GitHub repository owner/name")
    p_render.add_argument("--output", help="Optional output file path (prints to stdout if omitted)")

    p_prep = sub.add_parser("prepare", help="Bump pyproject.toml and Chart.yaml and print the Release PR body.")
    p_prep.add_argument("--version", help="Explicit version override (e.g., 1.0.0); validated against SemVer rules")
    p_prep.add_argument("--repo", default="kubernetes-sigs/inference-perf", help="GitHub repository owner/name")
    p_prep.add_argument("--head", default="HEAD", help="Git revision to inspect (default: HEAD)")
    p_prep.add_argument("--previous-tag", help="Override the previous release tag instead of auto-detecting")
    p_prep.add_argument("--dry-run", action="store_true", help="Print the planned bump and PR body without editing files")

    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    if args.command == "plan":
        return _cmd_plan(args, repo_root)
    if args.command == "verify":
        return _cmd_verify(args, repo_root)
    if args.command == "check-ready":
        return _cmd_check_ready(args, repo_root)
    if args.command == "render-release-body":
        return _cmd_render_release_body(args)
    return _cmd_prepare(args, repo_root)


if __name__ == "__main__":
    sys.exit(main())
