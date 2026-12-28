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
import subprocess
import sys
import urllib.error
from email.message import Message
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import release_version as rv  # noqa: E402


# Build a MergedPR fixture from a PR number and label names for offline release tests.
def _pr(number: int, *labels: str, title: str = "Change") -> rv.MergedPR:
    return rv.MergedPR(number=number, title=title, labels=labels)


# Build an ArtifactVersions fixture whose pyproject.toml and Chart.yaml fields all match version.
def _matching_artifacts(version: rv.Version) -> rv.ArtifactVersions:
    return rv.ArtifactVersions(
        pyproject_version=version.pep440,
        chart_version=version.semver,
        chart_app_version=version.tag,
    )


# Parsing v0.7.1, 0.8.0, and v1.0.0-rc.1 yields expected semver/PEP 440 forms; incomplete v1.2 raises ValueError.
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


# Prerelease versions sort below their matching stable release and compare numeric identifiers numerically per SemVer.
def test_version_ordering_handles_prereleases_and_stable() -> None:
    ordered = [
        rv.Version(0, 9, 0),
        rv.Version(1, 0, 0, "alpha"),
        rv.Version(1, 0, 0, "alpha.1"),
        rv.Version(1, 0, 0, "alpha.beta"),
        rv.Version(1, 0, 0, "rc.2"),
        rv.Version(1, 0, 0, "rc.10"),
        rv.Version(1, 0, 0),
        rv.Version(1, 0, 1),
    ]
    assert sorted(reversed(ordered)) == ordered


# Diffing old and new pyproject.toml detects added and changed runtime dependencies plus added and removed CLI scripts.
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
    assert diff.scripts_added == ("inference-perf-convert",)
    assert diff.scripts_removed == ("old-tool",)


# Evaluate pre-1.0 and post-1.0 PR label and packaging-diff inputs and verify the required bump level and proposed tag.
@pytest.mark.parametrize(
    ("previous", "prs", "pkg_diff", "expected_bump", "expected_tag"),
    [
        # Pre-1.0: features, deprecations, api-change, and new deps all bump minor (never auto-1.0.0).
        (rv.Version(0, 7, 0), [_pr(1, rv.KIND_FEATURE)], rv.PackagingDiff(), rv.BumpLevel.MINOR, "v0.8.0"),
        (rv.Version(0, 7, 1), [_pr(2, rv.KIND_DEPRECATION)], rv.PackagingDiff(), rv.BumpLevel.MINOR, "v0.8.0"),
        (rv.Version(0, 7, 1), [_pr(3, rv.KIND_API_CHANGE)], rv.PackagingDiff(), rv.BumpLevel.MINOR, "v0.8.0"),
        (
            rv.Version(0, 7, 1),
            [_pr(4, rv.KIND_CLEANUP)],
            rv.PackagingDiff(deps_added=("sympy>=1.13.0",)),
            rv.BumpLevel.MINOR,
            "v0.8.0",
        ),
        (
            rv.Version(0, 7, 1),
            [_pr(5, rv.KIND_BUG)],
            rv.PackagingDiff(deps_changed=("transformers==5.13.0 -> transformers==5.22.1",)),
            rv.BumpLevel.PATCH,
            "v0.7.2",
        ),
        (
            rv.Version(0, 7, 1),
            [_pr(6, rv.KIND_CLEANUP), _pr(7, rv.KIND_DOCUMENTATION)],
            rv.PackagingDiff(),
            rv.BumpLevel.NONE,
            None,
        ),
        # Post-1.0: api-change or removed CLI script bumps major; feature/deprecation/new CLI script bumps minor; bug bumps patch.
        (rv.Version(1, 2, 0), [_pr(10, rv.KIND_API_CHANGE)], rv.PackagingDiff(), rv.BumpLevel.MAJOR, "v2.0.0"),
        (
            rv.Version(1, 2, 0),
            [_pr(11, rv.KIND_CLEANUP)],
            rv.PackagingDiff(scripts_removed=("inference-perf-convert",)),
            rv.BumpLevel.MAJOR,
            "v2.0.0",
        ),
        (
            rv.Version(1, 2, 0),
            [_pr(12, rv.KIND_BUG)],
            rv.PackagingDiff(scripts_added=("inference-perf-new",)),
            rv.BumpLevel.MINOR,
            "v1.3.0",
        ),
        (rv.Version(1, 2, 0), [_pr(13, rv.KIND_BUG)], rv.PackagingDiff(), rv.BumpLevel.PATCH, "v1.2.1"),
    ],
)
def test_evaluate_release_bump_rules(
    previous: rv.Version,
    prs: list[rv.MergedPR],
    pkg_diff: rv.PackagingDiff,
    expected_bump: rv.BumpLevel,
    expected_tag: str | None,
) -> None:
    ev = rv.evaluate_release(previous, prs, pkg_diff)
    assert ev.required_bump == expected_bump
    assert (ev.proposed.tag if ev.proposed else None) == expected_tag


# Patch tag v0.7.1 carrying a feature PR and new runtime dependency off release-v0.7 fails branch and under-bump checks.
def test_verify_tag_blocks_feature_under_patch_tag() -> None:
    ev = rv.evaluate_release(
        rv.Version(0, 7, 0),
        [_pr(915, rv.KIND_FEATURE, title="Add zstd traces")],
        rv.PackagingDiff(deps_added=("backports.zstd>=1.0.0",)),
    )
    tag = rv.Version(0, 7, 1)
    errors = rv.verify_tag(tag=tag, evaluation=ev, artifacts=_matching_artifacts(tag), on_release_branch=False)
    assert any("must be cut from branch release-v0.7" in e for e in errors)
    assert any("under-bumps required minor version v0.8.0" in e for e in errors)


# Patch tag v1.2.1 on release-v1.2 with only a kind/bug PR and synced artifacts passes verify_tag cleanly.
def test_verify_tag_accepts_clean_patch_on_release_branch() -> None:
    ev = rv.evaluate_release(rv.Version(1, 2, 0), [_pr(42, rv.KIND_BUG)], rv.PackagingDiff())
    tag = rv.Version(1, 2, 1)
    assert rv.verify_tag(tag=tag, evaluation=ev, artifacts=_matching_artifacts(tag), on_release_branch=True) == []


# Deliberate v0.9.0 -> v1.0.0 jump passes; skipped v0.9.0 -> v0.11.0 fails; post-1.0 minor with api-change fails.
def test_verify_tag_progression_and_post_1_0_major_gate() -> None:
    ev_10 = rv.evaluate_release(rv.Version(0, 9, 0), [_pr(1, rv.KIND_FEATURE)], rv.PackagingDiff())
    v10 = rv.Version(1, 0, 0)
    assert rv.verify_tag(tag=v10, evaluation=ev_10, artifacts=_matching_artifacts(v10), on_release_branch=False) == []

    skipped = rv.Version(0, 11, 0)
    errors = rv.verify_tag(tag=skipped, evaluation=ev_10, artifacts=_matching_artifacts(skipped), on_release_branch=False)
    assert any("not a valid next version" in e for e in errors)

    ev_break = rv.evaluate_release(rv.Version(1, 0, 0), [_pr(2, rv.KIND_API_CHANGE)], rv.PackagingDiff())
    v11 = rv.Version(1, 1, 0)
    errors = rv.verify_tag(tag=v11, evaluation=ev_break, artifacts=_matching_artifacts(v11), on_release_branch=False)
    assert any("under-bumps required major version v2.0.0" in e for e in errors)


# Artifact mismatches, unlabeled patch PRs, non-PR patch commits, and --strict-labels all fail verify_tag.
def test_verify_tag_rejects_mismatched_artifacts_and_bad_labels() -> None:
    ev = rv.evaluate_release(
        rv.Version(0, 7, 0),
        [_pr(10), _pr(11, rv.KIND_BUG, rv.KIND_FEATURE)],
        rv.PackagingDiff(),
        non_pr_commits=("abc1234 (direct commit)",),
    )
    tag = rv.Version(0, 7, 1)
    bad_artifacts = rv.ArtifactVersions(pyproject_version="0.7.0", chart_version="0.7.0", chart_app_version="v0.7.0")
    errors = rv.verify_tag(tag=tag, evaluation=ev, artifacts=bad_artifacts, on_release_branch=True)
    assert any("pyproject.toml version" in e for e in errors)
    assert any("Chart.yaml version" in e for e in errors)
    assert any("Chart.yaml appVersion" in e for e in errors)
    assert any("cannot include unlabeled PRs" in e for e in errors)
    assert any("commits with no linked PR" in e for e in errors)

    ev_minor = rv.evaluate_release(rv.Version(0, 7, 0), [_pr(10), _pr(12, rv.KIND_FEATURE)], rv.PackagingDiff())
    v08 = rv.Version(0, 8, 0)
    assert rv.verify_tag(tag=v08, evaluation=ev_minor, artifacts=_matching_artifacts(v08), on_release_branch=False) == []
    strict_errors = rv.verify_tag(
        tag=v08, evaluation=ev_minor, artifacts=_matching_artifacts(v08), on_release_branch=False, strict_labels=True
    )
    assert any("--strict-labels" in e for e in strict_errors)


# A PR labelled kind/bug and kind/feature is legal, since require_kind.yml asks for at least one canonical kind.
# Its highest kind decides the bump: v0.8.0 after v0.7.0 passes, and patch tag v0.7.1 fails naming the feature.
def test_verify_tag_takes_the_highest_kind_of_a_pr_with_several() -> None:
    ev = rv.evaluate_release(
        rv.Version(0, 7, 0), [_pr(11, rv.KIND_BUG, rv.KIND_FEATURE, title="Add and fix")], rv.PackagingDiff()
    )
    assert ev.multi_labeled_prs == (11,)
    assert ev.required_bump == rv.BumpLevel.MINOR

    minor = rv.Version(0, 8, 0)
    assert rv.verify_tag(tag=minor, evaluation=ev, artifacts=_matching_artifacts(minor), on_release_branch=False) == []

    patch = rv.Version(0, 7, 1)
    errors = rv.verify_tag(tag=patch, evaluation=ev, artifacts=_matching_artifacts(patch), on_release_branch=True)
    assert errors == [
        "Tag v0.7.1 (patch) under-bumps required minor version v0.8.0. Triggering changes: #11 (kind/feature): Add and fix."
    ]


# Prerelease tag v1.0.0-rc.1 after v0.9.0 passes with matching PEP 440 artifacts; older prerelease v0.9.0-rc.1 fails.
def test_verify_tag_prerelease_rules() -> None:
    ev = rv.evaluate_release(rv.Version(0, 9, 0), [], rv.PackagingDiff())
    rc = rv.Version(1, 0, 0, "rc.1")
    assert rv.verify_tag(tag=rc, evaluation=ev, artifacts=_matching_artifacts(rc), on_release_branch=False) == []

    stale_rc = rv.Version(0, 9, 0, "rc.1")
    errors = rv.verify_tag(tag=stale_rc, evaluation=ev, artifacts=_matching_artifacts(stale_rc), on_release_branch=False)
    assert any("must target a version newer" in e for e in errors)


# v0.6.0-rc.2 while v0.6.0 is already tagged: the previous stable tag resolves to v0.5.0, since the search leaves out
# v0.6.0 itself, so only base_version_released=True makes verify_tag fail. With it False the same tag passes.
def test_verify_tag_rejects_a_prerelease_of_a_released_version() -> None:
    ev = rv.evaluate_release(rv.Version(0, 5, 0), [], rv.PackagingDiff())
    rc = rv.Version(0, 6, 0, "rc.2")
    errors = rv.verify_tag(
        tag=rc, evaluation=ev, artifacts=_matching_artifacts(rc), on_release_branch=False, base_version_released=True
    )
    assert errors == ["Prerelease tag v0.6.0-rc.2 targets v0.6.0, which is already released."]
    assert rv.verify_tag(tag=rc, evaluation=ev, artifacts=_matching_artifacts(rc), on_release_branch=False) == []


# With tags v0.5.0, v0.6.0, v0.6.1-rc.1 and a non-version tag in git: v0.6.0-rc.2 targets a released version,
# v0.6.1-rc.2 does not (only a prerelease of v0.6.1 exists), and neither does v0.7.0-rc.1.
def test_is_base_version_released_reads_stable_tags_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(rv, "_git", lambda _repo, *_args: "v0.5.0\nv0.6.0\nv0.6.1-rc.1\nnot-a-version\n")
    assert rv.is_base_version_released(tmp_path, rv.Version(0, 6, 0, "rc.2")) is True
    assert rv.is_base_version_released(tmp_path, rv.Version(0, 6, 1, "rc.2")) is False
    assert rv.is_base_version_released(tmp_path, rv.Version(0, 7, 0, "rc.1")) is False


# Runs git in repo with a fixed identity and signing off, so commits and tags work on any machine.
def _run_git(repo: Path, *args: str) -> None:
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    signing = ["-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false"]
    subprocess.run(["git", *identity, *signing, *args], cwd=repo, check=True, capture_output=True)


# Commits pyproject.toml and Chart.yaml at the versions tag expects, e.g. 0.6.0rc2, 0.6.0-rc.2 and v0.6.0-rc.2.
def _commit_release_files(repo: Path, tag: rv.Version) -> None:
    (repo / "pyproject.toml").write_text(f'[project]\nname = "probe"\nversion = "{tag.pep440}"\n', encoding="utf-8")
    chart = repo / "deploy/inference-perf/Chart.yaml"
    chart.parent.mkdir(parents=True, exist_ok=True)
    chart.write_text(f'version: {tag.semver}\nappVersion: "{tag.tag}"\n', encoding="utf-8")
    _run_git(repo, "add", "-A")
    _run_git(repo, "commit", "-q", "-m", f"Set versions for {tag.tag}")


# The verify command on a real git repo that has tagged v0.5.0 and v0.6.0, with no GitHub access. At a commit
# whose files say 0.6.0-rc.2, `verify --tag v0.6.0-rc.2` exits 1 and says v0.6.0 is already released. At a later
# commit whose files say 0.7.0-rc.1, `verify --tag v0.7.0-rc.1` exits 0.
def test_verify_command_rejects_a_prerelease_of_a_released_version(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run_git(tmp_path, "init", "-q", "-b", "main")
    for released in (rv.Version(0, 5, 0), rv.Version(0, 6, 0)):
        _commit_release_files(tmp_path, released)
        _run_git(tmp_path, "tag", released.tag)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_TOKEN", "unused")
    # no commit here names a PR, so the only lookups are the PRs of each commit, and there are none
    monkeypatch.setattr(rv, "_github_get", lambda _url, _token: [])

    _commit_release_files(tmp_path, rv.Version(0, 6, 0, "rc.2"))
    assert rv.main(["verify", "--tag", "v0.6.0-rc.2"]) == 1
    assert "Prerelease tag v0.6.0-rc.2 targets v0.6.0, which is already released." in capsys.readouterr().err

    _commit_release_files(tmp_path, rv.Version(0, 7, 0, "rc.1"))
    assert rv.main(["verify", "--tag", "v0.7.0-rc.1"]) == 0
    assert "Verified v0.7.0-rc.1 against v0.6.0" in capsys.readouterr().out


# Before 1.0 a kind/api-change PR requires a minor bump. Patch tag v0.7.2 after v0.7.1 with such a PR fails, and
# the error names the PR instead of ending in an empty list of triggering changes.
def test_verify_tag_names_the_api_change_behind_a_pre_1_0_under_bump() -> None:
    ev = rv.evaluate_release(
        rv.Version(0, 7, 1), [_pr(3, rv.KIND_API_CHANGE, title="Remove a config field")], rv.PackagingDiff()
    )
    tag = rv.Version(0, 7, 2)
    errors = rv.verify_tag(tag=tag, evaluation=ev, artifacts=_matching_artifacts(tag), on_release_branch=True)
    assert errors == [
        "Tag v0.7.2 (patch) under-bumps required minor version v0.8.0. "
        "Triggering changes: #3 (kind/api-change): Remove a config field."
    ]


# Post-1.0, a minor tag with both kind/api-change (#2) and kind/feature (#3) under-bumps required major v2.0.0;
# Triggering changes lists only the major trigger (#2) and omits the unrelated feature (#3).
def test_verify_tag_lists_only_major_triggers_on_major_under_bump() -> None:
    ev = rv.evaluate_release(
        rv.Version(1, 0, 0),
        [
            _pr(2, rv.KIND_API_CHANGE, title="Drop deprecated flag"),
            _pr(3, rv.KIND_FEATURE, title="Add new workload"),
        ],
        rv.PackagingDiff(),
    )
    tag = rv.Version(1, 1, 0)
    errors = rv.verify_tag(tag=tag, evaluation=ev, artifacts=_matching_artifacts(tag), on_release_branch=False)
    assert errors == [
        "Tag v1.1.0 (minor) under-bumps required major version v2.0.0. "
        "Triggering changes: #2 (kind/api-change): Drop deprecated flag."
    ]


# With merged stable tags v0.7.0 and v0.8.0: excluding v0.7.1-rc.1 keeps v0.8.0 as the previous stable tag, while
# excluding v0.8.0 drops only v0.8.0 itself and returns v0.7.0.
def test_find_previous_stable_tag_keeps_newer_merged_tags(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(rv, "_git", lambda _repo, *_args: "v0.7.0\nv0.8.0\n")
    assert rv.find_previous_stable_tag(tmp_path, "HEAD", exclude_tag=rv.Version(0, 7, 1, "rc.1")) == rv.Version(0, 8, 0)
    assert rv.find_previous_stable_tag(tmp_path, "HEAD", exclude_tag=rv.Version(0, 8, 0)) == rv.Version(0, 7, 0)


# In a real git repo with v0.7.0 and v0.8.0 on main (and v0.7.1 unreleased): v0.7.1-rc.1 pushed on main after v0.8.0
# exits 1 (not newer than v0.8.0), while v0.7.1-rc.1 on release-v0.7 branched from v0.7.0 exits 0 against v0.7.0.
def test_verify_command_rejects_out_of_order_patch_prerelease_on_main(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run_git(tmp_path, "init", "-q", "-b", "main")
    _commit_release_files(tmp_path, rv.Version(0, 7, 0))
    _run_git(tmp_path, "tag", "v0.7.0")
    _run_git(tmp_path, "branch", "release-v0.7")
    _commit_release_files(tmp_path, rv.Version(0, 8, 0))
    _run_git(tmp_path, "tag", "v0.8.0")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_TOKEN", "unused")
    monkeypatch.setattr(rv, "_github_get", lambda _url, _token: [])

    _commit_release_files(tmp_path, rv.Version(0, 7, 1, "rc.1"))
    assert rv.main(["verify", "--tag", "v0.7.1-rc.1"]) == 1
    assert "Prerelease tag v0.7.1-rc.1 must target a version newer than previous release v0.8.0." in capsys.readouterr().err

    _run_git(tmp_path, "checkout", "-q", "release-v0.7")
    _commit_release_files(tmp_path, rv.Version(0, 7, 1, "rc.1"))
    assert rv.main(["verify", "--tag", "v0.7.1-rc.1"]) == 0
    assert "Verified v0.7.1-rc.1 against v0.7.0" in capsys.readouterr().out


# fetch_prs_for_range uses --first-parent, records deleted PR 404/410s as non-PR commits, and resolves plain issues via SHA.
def test_fetch_prs_for_range_handles_deleted_pr_404_410_and_plain_issues(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen_git_args: list[tuple[str, ...]] = []

    def fake_git(_repo: Path, *args: str) -> str:
        seen_git_args.append(args)
        return (
            "aaaaaaa0000000\x00feat: live PR (#100)\n"
            "bbbbbbb0000000\x00Wait for readiness (#1021)\n"
            "ccccccc0000000\x00Gone PR (#1022)\n"
            "ddddddd0000000\x00fix: references plain issue (#1023)\n"
        )

    def fake_get(url: str, _token: str | None) -> object:
        if url.endswith("/issues/100"):
            return {
                "number": 100,
                "title": "feat: live PR",
                "labels": [{"name": "kind/feature"}],
                "pull_request": {"url": "https://api.github.com/repos/kubernetes-sigs/inference-perf/pulls/100"},
            }
        if url.endswith("/issues/1021"):
            raise urllib.error.HTTPError(url, 404, "Not Found", Message(), None)
        if url.endswith("/issues/1022"):
            raise urllib.error.HTTPError(url, 410, "Gone", Message(), None)
        if url.endswith("/issues/1023"):
            return {"number": 1023, "title": "Bug report issue", "labels": [{"name": "kind/bug"}]}
        if url.endswith("/commits/ddddddd0000000/pulls"):
            return [{"number": 2023, "title": "fix: actual PR", "labels": [{"name": "kind/bug"}]}]
        if "/commits/" in url and url.endswith("/pulls"):
            return []
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr(rv, "_git", fake_git)
    monkeypatch.setattr(rv, "_github_get", fake_get)

    prs, non_pr = rv.fetch_prs_for_range(tmp_path, "kubernetes-sigs/inference-perf", rv.Version(0, 7, 0), "HEAD", None)
    assert seen_git_args and "--first-parent" in seen_git_args[0]
    assert [pr.number for pr in prs] == [100, 2023]
    assert non_pr == ["bbbbbbb (Wait for readiness (#1021))", "ccccccc (Gone PR (#1022))"]


# _fetch_prs_for_commit ignores 404/410/422 responses, but re-raises 403/500 and network errors.
def test_fetch_prs_for_commit_propagates_api_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def make_http_error(code: int) -> object:
        def _fail(url: str, _token: str | None) -> object:
            raise urllib.error.HTTPError(url, code, f"HTTP {code}", Message(), None)

        return _fail

    for ignorable in (404, 410, 422):
        monkeypatch.setattr(rv, "_github_get", make_http_error(ignorable))
        assert rv._fetch_prs_for_commit("kubernetes-sigs/inference-perf", "deadbeef", None, set()) == []

    for fatal in (403, 500):
        monkeypatch.setattr(rv, "_github_get", make_http_error(fatal))
        with pytest.raises(urllib.error.HTTPError):
            rv._fetch_prs_for_commit("kubernetes-sigs/inference-perf", "deadbeef", None, set())

    def _fail_url(_url: str, _token: str | None) -> object:
        raise urllib.error.URLError("timeout")

    monkeypatch.setattr(rv, "_github_get", _fail_url)
    with pytest.raises(urllib.error.URLError):
        rv._fetch_prs_for_commit("kubernetes-sigs/inference-perf", "deadbeef", None, set())


# The keys mikepenz/release-changelog-builder-action reads from its configuration file at v3.7.3, the version
# publish-on-release.yml pins (mergeConfiguration in its src/utils.ts). It ignores any other key without a warning.
CHANGELOG_ACTION_CONFIG_KEYS = frozenset(
    {
        "max_tags_to_fetch",
        "max_pull_requests",
        "max_back_track_time_days",
        "exclude_merge_branches",
        "sort",
        "template",
        "pr_template",
        "empty_template",
        "categories",
        "ignore_labels",
        "label_extractor",
        "duplicate_filter",
        "transformers",
        "tag_resolver",
        "base_branches",
        "custom_placeholders",
        "trim_values",
    }
)


# The contents of .github/changelog-config.json.
def _changelog_config() -> dict[str, object]:
    cfg: dict[str, object] = json.loads((REPO_ROOT / ".github/changelog-config.json").read_text(encoding="utf-8"))
    return cfg


# Every key in .github/changelog-config.json is one the changelog action reads. A misspelled key such as
# "pr-template", or one the action never had such as "uncategorized_label", would be ignored and fails here.
def test_changelog_config_has_only_keys_the_changelog_action_reads() -> None:
    assert set(_changelog_config()) - CHANGELOG_ACTION_CONFIG_KEYS == set()


# A PR with no canonical kind/* label matches no category, and the action lists it only under ${{UNCATEGORIZED}}.
# The release notes template has that placeholder after ${{CHANGELOG}}, and each PR line credits its author.
def test_changelog_config_lists_unlabeled_prs_and_credits_authors() -> None:
    cfg = _changelog_config()
    template = cfg["template"]
    assert isinstance(template, str)
    assert template.index("${{CHANGELOG}}") < template.index("${{UNCATEGORIZED}}")
    assert cfg["pr_template"] == "- ${{TITLE}} (#${{NUMBER}}) (@${{AUTHOR}})"


# The changelog step of publish-on-release.yml sets ignorePreReleases, so the notes of a stable tag start at the
# previous stable tag and not at its own release candidate.
def test_release_changelog_starts_at_the_previous_stable_tag() -> None:
    rel_wf = yaml.safe_load((REPO_ROOT / ".github/workflows/publish-on-release.yml").read_text(encoding="utf-8"))
    steps = rel_wf["jobs"]["build-and-publish"]["steps"]
    changelog_steps = [step for step in steps if step.get("id") == "github_release"]
    assert len(changelog_steps) == 1
    assert changelog_steps[0]["with"]["ignorePreReleases"] is True


# publish-on-change.yml never tags an image :latest, on a push to main or on a manual run with chart_version=latest.
def test_publish_on_change_never_tags_latest() -> None:
    change_wf_text = (REPO_ROOT / ".github/workflows/publish-on-change.yml").read_text(encoding="utf-8")
    assert "inference-perf:latest" not in change_wf_text
    change_wf = yaml.safe_load(change_wf_text)
    version_steps = [step for step in change_wf["jobs"]["version"]["steps"] if step.get("id") == "get_version"]
    assert len(version_steps) == 1
    run_script = version_steps[0]["run"]
    assert 'if [[ "${VERSION}" == "latest" ]]; then' in run_script
    assert "exit 1" in run_script


# docker-manifest reads verify-tag's is_latest output and guards both imagetools create and inspect of :latest behind it;
# the per-arch docker job no longer prints an unconditional :latest tag.
def test_docker_manifest_gates_latest_on_is_latest() -> None:
    rel_wf = yaml.safe_load((REPO_ROOT / ".github/workflows/publish-on-release.yml").read_text(encoding="utf-8"))
    manifest = rel_wf["jobs"]["docker-manifest"]
    assert manifest["env"]["IS_LATEST"] == "${{ needs.verify-tag.outputs.is_latest }}"
    steps_by_name = {step["name"]: step["run"] for step in manifest["steps"] if "run" in step}
    create_run = steps_by_name["Create multi-arch manifest"]
    inspect_run = steps_by_name["Inspect multi-arch manifest"]
    guard = 'if [[ "${IS_LATEST}" == "true" ]]; then'
    assert guard in create_run
    assert create_run.index(guard) < create_run.index("${IMAGE_NAME}:latest")
    assert guard in inspect_run
    assert inspect_run.index(guard) < inspect_run.index("${IMAGE_NAME}:latest")
    docker_runs = "\n".join(step["run"] for step in rel_wf["jobs"]["docker"]["steps"] if "run" in step)
    assert ":latest" not in docker_runs


# .github/changelog-config.json covers every canonical kind/* label and publish workflows gate publishing and :latest.
def test_changelog_config_and_release_workflows_are_wired() -> None:
    cfg = json.loads((REPO_ROOT / ".github/changelog-config.json").read_text(encoding="utf-8"))
    configured_labels = {label for cat in cfg["categories"] for label in cat["labels"]}
    assert configured_labels == rv.ALLOWED_KIND_LABELS
    assert "${{UNCATEGORIZED}}" in cfg["template"]

    rel_wf_text = (REPO_ROOT / ".github/workflows/publish-on-release.yml").read_text(encoding="utf-8")
    rel_wf = yaml.safe_load(rel_wf_text)
    jobs = rel_wf["jobs"]
    assert "verify-tag" in jobs
    for job_name in ("build-and-publish", "python-package", "docker", "docker-manifest", "helm-chart"):
        needs = jobs[job_name]["needs"]
        needs_list = [needs] if isinstance(needs, str) else list(needs)
        assert "verify-tag" in needs_list
    assert "helm registry copy" not in rel_wf_text

    change_wf = (REPO_ROOT / ".github/workflows/publish-on-change.yml").read_text(encoding="utf-8")
    assert (
        'DOCKER_TAGS="quay.io/inference-perf/inference-perf:${SHA_SHORT},quay.io/inference-perf/inference-perf:main"'
        in change_wf
    )
    assert "helm registry copy" not in change_wf
