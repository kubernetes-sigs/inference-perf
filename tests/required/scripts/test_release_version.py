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
"""Unit tests for release version calculation, tag verification, and release workflow constraints."""

from __future__ import annotations

import json
import sys
import urllib.error
from email.message import Message
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import release_version as rv  # noqa: E402


def _pr(number: int, *labels: str, title: str = "Change", author: str = "dev") -> rv.MergedPR:
    return rv.MergedPR(number=number, title=title, author=author, labels=labels)


def _matching_artifacts(version: rv.Version) -> rv.ArtifactVersions:
    return rv.ArtifactVersions(
        pyproject_version=version.pep440,
        chart_version=version.semver,
        chart_app_version=version.tag,
    )


def test_parse_version_variants() -> None:
    assert rv.parse_version("v0.7.1") == rv.Version(0, 7, 1)
    assert rv.parse_version("0.8.0") == rv.Version(0, 8, 0)
    rc = rv.parse_version("v1.0.0-rc.1")
    assert rc == rv.Version(1, 0, 0, "rc.1")
    assert rc.is_prerelease
    assert rc.pep440 == "1.0.0rc1"
    assert rc.semver == "1.0.0-rc.1"
    assert rc.tag == "v1.0.0-rc.1"
    with pytest.raises(ValueError, match="Invalid semantic version"):
        rv.parse_version("v1.2")


def test_compute_packaging_diff_detects_deps_and_scripts() -> None:
    old = """
[project]
name = "inference-perf"
version = "0.7.0"
dependencies = ["pydantic>=2.10.6", "transformers==5.13.0"]

[project.scripts]
inference-perf = "inference_perf:main_cli"
old-tool = "inference_perf:old"
"""
    new = """
[project]
name = "inference-perf"
version = "0.8.0"
dependencies = ["pydantic>=2.10.6", "transformers==5.22.1", "sympy>=1.13.0,<1.15"]

[project.scripts]
inference-perf = "inference_perf:main_cli"
inference-perf-convert = "inference_perf.tools.convert:main_cli"
"""
    diff = rv.compute_packaging_diff(old, new)
    assert diff.deps_added == ("sympy>=1.13.0,<1.15",)
    assert diff.deps_changed == ("transformers==5.13.0 -> transformers==5.22.1",)
    assert diff.deps_removed == ()
    assert diff.scripts_added == ("inference-perf-convert",)
    assert diff.scripts_removed == ("old-tool",)
    assert diff.has_minor_change
    assert diff.has_major_change


@pytest.mark.parametrize(
    ("previous", "prs", "pkg_diff", "expected_bump", "expected_tag"),
    [
        # Pre-1.0 rules: features, deprecations, api-change, and new deps all bump minor (never auto-1.0.0).
        (rv.Version(0, 7, 0), [_pr(1, rv.KIND_FEATURE)], rv.PackagingDiff(), rv.BumpLevel.MINOR, "v0.8.0"),
        (rv.Version(0, 7, 1), [_pr(2, rv.KIND_DEPRECATION)], rv.PackagingDiff(), rv.BumpLevel.MINOR, "v0.8.0"),
        (rv.Version(0, 7, 1), [_pr(3, rv.KIND_API_CHANGE)], rv.PackagingDiff(), rv.BumpLevel.MINOR, "v0.8.0"),
        (
            rv.Version(0, 7, 1),
            [_pr(4, rv.KIND_CLEANUP)],
            rv.PackagingDiff(deps_added=("sympy>=1.13",)),
            rv.BumpLevel.MINOR,
            "v0.8.0",
        ),
        (rv.Version(0, 7, 1), [_pr(5, rv.KIND_BUG)], rv.PackagingDiff(), rv.BumpLevel.PATCH, "v0.7.2"),
        (
            rv.Version(0, 7, 1),
            [_pr(6, rv.KIND_CLEANUP), _pr(7, rv.KIND_DOCUMENTATION)],
            rv.PackagingDiff(),
            rv.BumpLevel.NONE,
            None,
        ),
        # Post-1.0 rules: api-change or removed CLI script forces MAJOR.
        (rv.Version(1, 0, 0), [_pr(10, rv.KIND_API_CHANGE)], rv.PackagingDiff(), rv.BumpLevel.MAJOR, "v2.0.0"),
        (
            rv.Version(1, 2, 0),
            [_pr(11, rv.KIND_CLEANUP)],
            rv.PackagingDiff(scripts_removed=("old-cli",)),
            rv.BumpLevel.MAJOR,
            "v2.0.0",
        ),
        (rv.Version(1, 2, 0), [_pr(12, rv.KIND_FEATURE)], rv.PackagingDiff(), rv.BumpLevel.MINOR, "v1.3.0"),
        (rv.Version(1, 2, 0), [_pr(13, rv.KIND_DEPRECATION)], rv.PackagingDiff(), rv.BumpLevel.MINOR, "v1.3.0"),
        (rv.Version(1, 2, 0), [_pr(14, rv.KIND_BUG)], rv.PackagingDiff(), rv.BumpLevel.PATCH, "v1.2.1"),
    ],
)
def test_evaluate_release_matrix(
    previous: rv.Version,
    prs: list[rv.MergedPR],
    pkg_diff: rv.PackagingDiff,
    expected_bump: rv.BumpLevel,
    expected_tag: str | None,
) -> None:
    ev = rv.evaluate_release(previous, prs, pkg_diff)
    assert ev.required_bump == expected_bump
    assert (ev.proposed.tag if ev.proposed else None) == expected_tag


def test_verify_tag_blocks_v071_style_feature_patch() -> None:
    ev = rv.evaluate_release(
        rv.Version(0, 7, 0),
        [_pr(840, rv.KIND_FEATURE, title="feat: support embeddings API")],
        rv.PackagingDiff(deps_added=("sympy>=1.13.0,<1.15",)),
    )
    tag = rv.Version(0, 7, 1)
    errors = rv.verify_tag(tag, ev, _matching_artifacts(tag), on_release_branch=False)
    assert any("must be cut from branch release-v0.7" in e for e in errors)
    assert any("under-bumps required minor version v0.8.0" in e for e in errors)


def test_verify_tag_accepts_valid_patch_on_release_branch() -> None:
    ev = rv.evaluate_release(rv.Version(0, 8, 0), [_pr(1200, rv.KIND_BUG, title="fix crash")], rv.PackagingDiff())
    tag = rv.Version(0, 8, 1)
    errors = rv.verify_tag(tag, ev, _matching_artifacts(tag), on_release_branch=True)
    assert errors == []


def test_verify_tag_rejects_unlabeled_pr_on_patch_but_warns_on_minor() -> None:
    ev = rv.evaluate_release(rv.Version(0, 8, 0), [_pr(1201, title="unlabeled")], rv.PackagingDiff())
    patch_tag = rv.Version(0, 8, 1)
    patch_errors = rv.verify_tag(patch_tag, ev, _matching_artifacts(patch_tag), on_release_branch=True)
    assert any("cannot include unlabeled PRs" in e for e in patch_errors)

    minor_tag = rv.Version(0, 9, 0)
    assert rv.verify_tag(minor_tag, ev, _matching_artifacts(minor_tag), on_release_branch=False) == []
    strict_errors = rv.verify_tag(minor_tag, ev, _matching_artifacts(minor_tag), on_release_branch=False, strict_labels=True)
    assert any("--strict-labels" in e for e in strict_errors)


def test_verify_tag_allows_deliberate_jump_to_v1_0_0_and_blocks_skips() -> None:
    ev = rv.evaluate_release(rv.Version(0, 9, 0), [_pr(1300, rv.KIND_FEATURE)], rv.PackagingDiff())
    v1 = rv.Version(1, 0, 0)
    assert rv.verify_tag(v1, ev, _matching_artifacts(v1), on_release_branch=False) == []

    skipped = rv.Version(0, 11, 0)
    errors = rv.verify_tag(skipped, ev, _matching_artifacts(skipped), on_release_branch=False)
    assert any("not a valid next version" in e for e in errors)


def test_verify_tag_blocks_minor_when_post_1_0_breaking_change_present() -> None:
    ev = rv.evaluate_release(rv.Version(1, 0, 0), [_pr(1400, rv.KIND_API_CHANGE)], rv.PackagingDiff())
    minor = rv.Version(1, 1, 0)
    errors = rv.verify_tag(minor, ev, _matching_artifacts(minor), on_release_branch=False)
    assert any("under-bumps required major version v2.0.0" in e for e in errors)


def test_verify_tag_checks_artifact_mismatch_and_prerelease() -> None:
    ev = rv.evaluate_release(rv.Version(0, 7, 1), [_pr(1151, rv.KIND_FEATURE)], rv.PackagingDiff())
    tag = rv.Version(0, 8, 0)
    bad = rv.ArtifactVersions("0.7.1", "0.7.1", "v0.7.1")
    errors = rv.verify_tag(tag, ev, bad, on_release_branch=False)
    assert len(errors) == 3

    rc = rv.Version(1, 0, 0, "rc.1")
    assert rv.verify_tag(rc, ev, _matching_artifacts(rc), on_release_branch=False) == []


def test_update_release_artifact_texts_round_trip() -> None:
    pyproject = '[project]\nname = "inference-perf"\nversion = "0.7.1"\n'
    chart = 'apiVersion: v2\nname: inference-perf\nversion: 0.7.1\nappVersion: "v0.7.1"\n'
    new_py, new_chart = rv.update_release_artifact_texts(pyproject, chart, rv.Version(0, 8, 0))
    parsed = rv.parse_artifact_versions(new_py, new_chart)
    assert parsed == rv.ArtifactVersions("0.8.0", "0.8.0", "v0.8.0")


def test_merge_draft_body_preserves_human_summary() -> None:
    existing = f"{rv.DRAFT_MARKER}\n\n## Summary\n\nHand-written highlights.\n\n{rv.DRAFT_BODY_MARKER}\n\nold generated body\n"
    merged = rv.merge_draft_body(existing, "## Release Plan\n\nnew generated body\n")
    assert "Hand-written highlights." in merged
    assert "new generated body" in merged
    assert "old generated body" not in merged


def test_changelog_config_maps_every_allowed_kind_label() -> None:
    config_path = REPO_ROOT / rv.CHANGELOG_CONFIG_PATH
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    mapped_labels: set[str] = set()
    for category in raw["categories"]:
        mapped_labels.update(category["labels"])
    assert rv.ALLOWED_KIND_LABELS <= mapped_labels, (
        f"{rv.CHANGELOG_CONFIG_PATH} is missing canonical kind/* labels: {rv.ALLOWED_KIND_LABELS - mapped_labels}"
    )
    assert raw.get("uncategorized_label"), f"{rv.CHANGELOG_CONFIG_PATH} must define uncategorized_label"


def test_release_workflows_enforce_verify_tag_and_preserve_latest() -> None:
    publish_release = yaml.safe_load((REPO_ROOT / ".github/workflows/publish-on-release.yml").read_text(encoding="utf-8"))
    jobs = publish_release["jobs"]
    assert "verify-tag" in jobs
    for gated_job in ("build-and-publish", "helm-chart"):
        needs = jobs[gated_job].get("needs")
        needs_list = [needs] if isinstance(needs, str) else list(needs or [])
        assert "verify-tag" in needs_list, f"{gated_job} must depend on verify-tag"

    publish_change = (REPO_ROOT / ".github/workflows/publish-on-change.yml").read_text(encoding="utf-8")
    # Dev push branch must not overwrite quay.io/inference-perf/inference-perf:latest.
    assert "inference-perf:latest,quay.io/inference-perf/inference-perf:main" not in publish_change


def test_fetch_prs_for_range_handles_deleted_pr_404(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fake_git(_repo: Path, *_args: str) -> str:
        return "aaaaaaa0000000\x00feat: live PR (#100)\nbbbbbbb0000000\x00Wait for readiness (#1021)\n"

    def fake_request(url: str, _token: str | None, **_kwargs: object) -> object:
        if url.endswith("/issues/100"):
            return {"number": 100, "title": "feat: live PR", "user": {"login": "alice"}, "labels": [{"name": "kind/feature"}]}
        if url.endswith("/issues/1021"):
            raise urllib.error.HTTPError(url, 404, "Not Found", Message(), None)
        if "/commits/" in url and url.endswith("/pulls"):
            return []
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr(rv, "_git", fake_git)
    monkeypatch.setattr(rv, "_github_request", fake_request)

    prs, non_pr = rv.fetch_prs_for_range(tmp_path, "kubernetes-sigs/inference-perf", rv.Version(0, 7, 0), "HEAD", None)
    assert len(prs) == 1
    assert prs[0].number == 100
    assert non_pr == ["bbbbbbb (Wait for readiness (#1021))"]
