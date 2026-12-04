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


# Build a MergedPR fixture from a PR number and label names for offline release tests.
def _pr(number: int, *labels: str, title: str = "Change", author: str = "dev") -> rv.MergedPR:
    return rv.MergedPR(number=number, title=title, author=author, labels=labels)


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
    assert rv.Version(1, 0, 0, "rc.1") < rv.Version(1, 0, 0)
    assert rv.Version(1, 0, 0) > rv.Version(1, 0, 0, "rc.1")
    assert rv.Version(1, 0, 0, "rc.1") <= rv.Version(1, 0, 0, "rc.1")
    assert rv.Version(1, 0, 0) >= rv.Version(1, 0, 0, "rc.1")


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
    assert diff.deps_removed == ()
    assert diff.scripts_added == ("inference-perf-convert",)
    assert diff.scripts_removed == ("old-tool",)


# Evaluate pre-1.0 and post-1.0 PR label and packaging-diff inputs and verify the required bump level and proposed tag.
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


# Changed runtime dependency pins follow PR kind/* intent (allowing CVE patch bumps) and appear in the Draft Release body.
def test_changed_runtime_dep_pin_follows_pr_kind_and_shows_in_draft() -> None:
    pin_diff = rv.PackagingDiff(deps_changed=("aiohttp>=3.11.11 -> aiohttp>=3.11.15",))

    cleanup_ev = rv.evaluate_release(rv.Version(1, 0, 0), [_pr(1500, rv.KIND_CLEANUP)], pin_diff)
    assert cleanup_ev.required_bump == rv.BumpLevel.NONE
    assert cleanup_ev.proposed is None

    cve_ev = rv.evaluate_release(rv.Version(1, 0, 0), [_pr(1501, rv.KIND_BUG, title="fix CVE")], pin_diff)
    assert cve_ev.required_bump == rv.BumpLevel.PATCH
    patch_tag = rv.Version(1, 0, 1)
    assert rv.verify_tag(patch_tag, cve_ev, _matching_artifacts(patch_tag), on_release_branch=True) == []

    feat_ev = rv.evaluate_release(rv.Version(1, 0, 0), [_pr(1502, rv.KIND_FEATURE, title="new model")], pin_diff)
    assert feat_ev.required_bump == rv.BumpLevel.MINOR

    plan = rv.PlanResult(
        previous_tag="v1.0.0",
        head="abcdef1234567",
        evaluation=cve_ev,
        prs=[_pr(1501, rv.KIND_BUG, title="fix CVE")],
        packaging_diff=pin_diff,
    )
    body = rv.render_draft_body(plan, rv.ChangelogConfig(categories=()))
    assert "**Runtime dependency pin changes (informational):** aiohttp>=3.11.11 -> aiohttp>=3.11.15" in body


# Tagging v0.7.1 from main with a feature PR and added runtime dep fails on both release-branch and under-bump checks.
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


# A bug-only diff on release-v0.8 with matching artifacts passes verify_tag for v0.8.1 with zero errors.
def test_verify_tag_accepts_valid_patch_on_release_branch() -> None:
    ev = rv.evaluate_release(rv.Version(0, 8, 0), [_pr(1200, rv.KIND_BUG, title="fix crash")], rv.PackagingDiff())
    tag = rv.Version(0, 8, 1)
    errors = rv.verify_tag(tag, ev, _matching_artifacts(tag), on_release_branch=True)
    assert errors == []


# Unlabeled PRs fail verify_tag on patch tags, pass by default on minor tags, and fail on minor tags with strict_labels=True.
def test_verify_tag_rejects_unlabeled_pr_on_patch_but_warns_on_minor() -> None:
    ev = rv.evaluate_release(rv.Version(0, 8, 0), [_pr(1201, title="unlabeled")], rv.PackagingDiff())
    patch_tag = rv.Version(0, 8, 1)
    patch_errors = rv.verify_tag(patch_tag, ev, _matching_artifacts(patch_tag), on_release_branch=True)
    assert any("cannot include unlabeled PRs" in e for e in patch_errors)

    minor_tag = rv.Version(0, 9, 0)
    assert rv.verify_tag(minor_tag, ev, _matching_artifacts(minor_tag), on_release_branch=False) == []
    strict_errors = rv.verify_tag(minor_tag, ev, _matching_artifacts(minor_tag), on_release_branch=False, strict_labels=True)
    assert any("--strict-labels" in e for e in strict_errors)


# Jumping from v0.9.0 to v1.0.0 is accepted, while skipping a minor version (v0.9.0 to v0.11.0) is rejected.
def test_verify_tag_allows_deliberate_jump_to_v1_0_0_and_blocks_skips() -> None:
    ev = rv.evaluate_release(rv.Version(0, 9, 0), [_pr(1300, rv.KIND_FEATURE)], rv.PackagingDiff())
    v1 = rv.Version(1, 0, 0)
    assert rv.verify_tag(v1, ev, _matching_artifacts(v1), on_release_branch=False) == []

    skipped = rv.Version(0, 11, 0)
    errors = rv.verify_tag(skipped, ev, _matching_artifacts(skipped), on_release_branch=False)
    assert any("not a valid next version" in e for e in errors)


# Post-1.0, a PR carrying kind/api-change blocks a minor v1.1.0 tag and demands v2.0.0.
def test_verify_tag_blocks_minor_when_post_1_0_breaking_change_present() -> None:
    ev = rv.evaluate_release(rv.Version(1, 0, 0), [_pr(1400, rv.KIND_API_CHANGE)], rv.PackagingDiff())
    minor = rv.Version(1, 1, 0)
    errors = rv.verify_tag(minor, ev, _matching_artifacts(minor), on_release_branch=False)
    assert any("under-bumps required major version v2.0.0" in e for e in errors)


# Mismatched pyproject.toml and Chart.yaml versions produce three errors; a matching v1.0.0-rc.1 prerelease passes.
def test_verify_tag_checks_artifact_mismatch_and_prerelease() -> None:
    ev = rv.evaluate_release(rv.Version(0, 7, 1), [_pr(1151, rv.KIND_FEATURE)], rv.PackagingDiff())
    tag = rv.Version(0, 8, 0)
    bad = rv.ArtifactVersions("0.7.1", "0.7.1", "v0.7.1")
    errors = rv.verify_tag(tag, ev, bad, on_release_branch=False)
    assert len(errors) == 3

    rc = rv.Version(1, 0, 0, "rc.1")
    assert rv.verify_tag(rc, ev, _matching_artifacts(rc), on_release_branch=False) == []


# Updating pyproject.toml and Chart.yaml text to v0.8.0 parses back to matching ArtifactVersions fields.
def test_update_release_artifact_texts_round_trip() -> None:
    pyproject = '[project]\nname = "inference-perf"\nversion = "0.7.1"\n'
    chart = 'apiVersion: v2\nname: inference-perf\nversion: 0.7.1\nappVersion: "v0.7.1"\n'
    new_py, new_chart = rv.update_release_artifact_texts(pyproject, chart, rv.Version(0, 8, 0))
    parsed = rv.parse_artifact_versions(new_py, new_chart)
    assert parsed == rv.ArtifactVersions("0.8.0", "0.8.0", "v0.8.0")


# Merging a new generated section replaces text below DRAFT_BODY_MARKER while keeping human summary text above it.
def test_merge_draft_body_preserves_human_summary() -> None:
    existing = f"{rv.DRAFT_MARKER}\n\n## Summary\n\nHand-written highlights.\n\n{rv.DRAFT_BODY_MARKER}\n\nold generated body\n"
    merged = rv.merge_draft_body(existing, "## Release Plan\n\nnew generated body\n")
    assert "Hand-written highlights." in merged
    assert "new generated body" in merged
    assert "old generated body" not in merged


# .github/changelog-config.json covers every canonical kind/* label in ALLOWED_KIND_LABELS and sets uncategorized_label.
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


# Check release workflows wire verify-tag, workflow_call, dynamic builds, atomic release order, cut-release.yml, and release-v* triggers.
def test_release_workflows_enforce_verify_tag_and_preserve_latest() -> None:
    publish_release_text = (REPO_ROOT / ".github/workflows/publish-on-release.yml").read_text(encoding="utf-8")
    publish_release = yaml.safe_load(publish_release_text)
    triggers = publish_release.get("on", publish_release.get(True, {}))
    assert "workflow_call" in triggers
    jobs = publish_release["jobs"]
    assert "verify-tag" in jobs
    assert {"tag_name", "is_prerelease", "is_latest", "pep440_version", "semver_version"} <= set(
        jobs["verify-tag"].get("outputs", {})
    )
    for gated_job in ("build-and-publish", "python-package", "docker", "helm-chart"):
        needs = jobs[gated_job].get("needs")
        needs_list = [needs] if isinstance(needs, str) else list(needs or [])
        assert "verify-tag" in needs_list, f"{gated_job} must depend on verify-tag"

    # GitHub Release publishes only after PyPI and Docker succeed so broken uploads never leak a live release.
    publish_needs = jobs["build-and-publish"].get("needs", [])
    assert {"verify-tag", "python-package", "docker"} <= set(publish_needs)

    gh_release_steps = [
        step for step in jobs["build-and-publish"]["steps"] if "softprops/action-gh-release" in step.get("uses", "")
    ]
    assert len(gh_release_steps) == 1
    gh_with = gh_release_steps[0]["with"]
    assert "tag_name" in gh_with
    assert "body_path" in gh_with
    assert "needs.verify-tag.outputs.is_prerelease" in str(gh_with.get("prerelease"))
    assert "needs.verify-tag.outputs.is_latest" in str(gh_with.get("make_latest"))

    assert "sed -i" not in publish_release_text
    assert "fetch-depth" in json.dumps(jobs["python-package"])
    assert "VERSION=" in json.dumps(jobs["docker"])
    assert "needs.verify-tag.outputs.is_latest" in json.dumps(jobs["docker"])
    assert "needs.verify-tag.outputs.is_latest" in json.dumps(jobs["helm-chart"])

    cut_release = yaml.safe_load((REPO_ROOT / ".github/workflows/cut-release.yml").read_text(encoding="utf-8"))
    cut_jobs = cut_release["jobs"]
    assert {"plan-and-verify", "tag-and-branch", "publish"} <= set(cut_jobs)
    assert cut_jobs["publish"].get("uses") == "./.github/workflows/publish-on-release.yml"

    draft_release_text = (REPO_ROOT / ".github/workflows/draft-release.yml").read_text(encoding="utf-8")
    assert "release-v*" in draft_release_text
    assert "--target-branch" in draft_release_text

    test_release_text = (REPO_ROOT / ".github/workflows/test-release.yml").read_text(encoding="utf-8")
    assert "sed -i" not in test_release_text
    assert "SETUPTOOLS_SCM_PRETEND_VERSION" in test_release_text

    for wf in ("format.yml", "unit_test.yml", "coverage.yml", "e2e_test-on-change.yml"):
        wf_text = (REPO_ROOT / ".github/workflows" / wf).read_text(encoding="utf-8")
        assert "release-v*" in wf_text, f"{wf} must run on release-v* branches for patch releases"

    publish_change = (REPO_ROOT / ".github/workflows/publish-on-change.yml").read_text(encoding="utf-8")
    # Dev push branch must not overwrite quay.io/inference-perf/inference-perf:latest.
    assert "inference-perf:latest,quay.io/inference-perf/inference-perf:main" not in publish_change


# Untouched default draft summary returns empty, while custom summary text is kept and placeholder lines are stripped.
def test_extract_draft_summary_filters_placeholders() -> None:
    default_body = rv.merge_draft_body(None, "## Release Plan\n\nauto\n")
    assert rv.extract_draft_summary(default_body) == ""
    assert rv.extract_draft_summary("no markers here") == ""

    edited = (
        f"{rv.DRAFT_MARKER}\n\n"
        "## Summary\n\n"
        "New embeddings API and latency fixes.\n"
        f"{rv.DEFAULT_SUMMARY_PLACEHOLDERS[2]}\n\n"
        f"{rv.DRAFT_BODY_MARKER}\n\n"
        "## Release Plan\n"
    )
    assert rv.extract_draft_summary(edited) == "## Summary\n\nNew embeddings API and latency fixes."


# Rendered GitHub Release body prepends a human summary when present, omits it when empty, and formats PEP 440 pip installs.
def test_render_release_body_includes_summary_and_pep440() -> None:
    rc = rv.parse_version("v1.0.0-rc.1")
    with_summary = rv.render_release_body(rc, "- feat (#1)", "@alice", summary="## Summary\n\nRC highlights.")
    assert "## Summary\n\nRC highlights.\n\n## What's Changed" in with_summary
    assert "`pip install inference-perf==1.0.0rc1`" in with_summary
    assert "--version 1.0.0-rc.1" in with_summary

    without_summary = rv.render_release_body(rv.Version(0, 8, 0), "- feat (#1)", "@alice")
    assert "## Summary" not in without_summary
    assert "`pip install inference-perf==0.8.0`" in without_summary


# Prereleases and backport patches behind a higher stable tag are never latest; the highest stable release or its patch is latest.
def test_is_latest_stable_tag_rules(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(rv, "_git", lambda _root, *_args: "v0.7.0\nv0.7.1\nv0.8.0\nv1.0.0-rc.1\n")
    assert rv.is_latest_stable_tag(tmp_path, rv.Version(0, 8, 0)) is True
    assert rv.is_latest_stable_tag(tmp_path, rv.Version(0, 8, 1)) is True
    assert rv.is_latest_stable_tag(tmp_path, rv.Version(0, 9, 0)) is True
    assert rv.is_latest_stable_tag(tmp_path, rv.Version(0, 7, 2)) is False
    assert rv.is_latest_stable_tag(tmp_path, rv.Version(1, 0, 0, "rc.1")) is False


# Patch-only commits on main promote the Draft Release tag to the next minor instead of proposing an invalid patch tag on main.
def test_sync_draft_release_never_proposes_patch_on_main(monkeypatch: pytest.MonkeyPatch) -> None:
    ev = rv.evaluate_release(rv.Version(0, 8, 0), [_pr(1200, rv.KIND_BUG, title="fix timer")], rv.PackagingDiff())
    assert rv.resolve_draft_tag(ev, target_branch="main") == rv.Version(0, 9, 0)
    assert rv.resolve_draft_tag(ev, target_branch="release-v0.8") == rv.Version(0, 8, 1)

    plan = rv.PlanResult(previous_tag="v0.8.0", head="abcdef1234567", evaluation=ev, prs=[_pr(1200, rv.KIND_BUG)])
    config = rv.ChangelogConfig(categories=(rv.ChangelogCategory("### Bug Fixes", (rv.KIND_BUG,)),))
    sent_payloads: list[dict[str, object]] = []

    def fake_request(
        url: str,
        _token: str | None,
        method: str = "GET",
        payload: dict[str, object] | None = None,
    ) -> object:
        if method == "GET":
            return []
        assert payload is not None
        sent_payloads.append(dict(payload))
        return {"html_url": "https://github.com/example/releases/1"}

    monkeypatch.setattr(rv, "_github_request", fake_request)
    msg = rv.sync_draft_release("kubernetes-sigs/inference-perf", plan, config, token="tok")
    assert "v0.9.0" in msg
    assert len(sent_payloads) == 1
    assert sent_payloads[0]["tag_name"] == "v0.9.0"
    assert sent_payloads[0]["target_commitish"] == "main"
    assert "cut `v0.8.1` from `release-v0.8`" in str(sent_payloads[0]["body"])


# prepare-release checks the real git release branch: it rejects a patch cut from main and accepts a patch on release-v0.8 or a minor override on main.
def test_cmd_prepare_enforces_release_branch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ev = rv.evaluate_release(rv.Version(0, 8, 0), [_pr(1200, rv.KIND_BUG, title="fix timer")], rv.PackagingDiff())
    plan = rv.PlanResult(previous_tag="v0.8.0", head="abcdef1234567", evaluation=ev, prs=[_pr(1200, rv.KIND_BUG)])
    monkeypatch.setattr(rv, "build_plan", lambda *_args, **_kwargs: plan)
    monkeypatch.setattr(rv, "load_changelog_config", lambda _p: rv.ChangelogConfig(categories=()))

    # On main (not on release-v0.8), patch prepare fails with branch error and hint.
    monkeypatch.setattr(rv, "is_commit_on_release_branch", lambda *_args: False)
    assert rv.main(["prepare", "--dry-run"]) == 1
    err = capsys.readouterr().err
    assert "must be cut from branch release-v0.8" in err
    assert "--version 0.9.0" in err

    # Explicit minor override on main passes dry-run.
    assert rv.main(["prepare", "--version", "0.9.0", "--dry-run"]) == 0
    assert "v0.9.0" in capsys.readouterr().out

    # On release-v0.8, patch prepare passes dry-run.
    monkeypatch.setattr(rv, "is_commit_on_release_branch", lambda *_args: True)
    assert rv.main(["prepare", "--dry-run"]) == 0
    assert "v0.8.1" in capsys.readouterr().out


# verify writes is_prerelease, is_latest, pep440_version, and semver_version to --github-output when verification passes.
def test_cmd_verify_writes_github_outputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ev = rv.evaluate_release(rv.Version(0, 9, 0), [_pr(1300, rv.KIND_FEATURE)], rv.PackagingDiff())
    plan = rv.PlanResult(previous_tag="v0.9.0", head="abcdef1234567", evaluation=ev, prs=[_pr(1300, rv.KIND_FEATURE)])
    monkeypatch.setattr(rv, "_git", lambda _root, *args: "abcdef1234567\n" if args[0] == "rev-parse" else "v0.9.0\n")
    monkeypatch.setattr(rv, "build_plan", lambda *_args, **_kwargs: plan)
    monkeypatch.setattr(
        rv,
        "_git_show_optional",
        lambda _root, _rev, path: (
            '[project]\nversion = "1.0.0rc1"\n'
            if path == rv.PYPROJECT_PATH
            else 'version: 1.0.0-rc.1\nappVersion: "v1.0.0-rc.1"\n'
        ),
    )
    out_file = tmp_path / "github_output.txt"
    assert rv.main(["verify", "--tag", "v1.0.0-rc.1", "--github-output", str(out_file)]) == 0
    written = dict(line.split("=", 1) for line in out_file.read_text(encoding="utf-8").splitlines())
    assert written == {
        "is_prerelease": "true",
        "is_latest": "false",
        "pep440_version": "1.0.0rc1",
        "semver_version": "1.0.0-rc.1",
    }


# render-release-body fetches the human summary from the matching Draft Release and writes the full body to --output.
def test_cmd_render_release_body_reads_matching_draft_summary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    drafts = [
        {
            "draft": False,
            "tag_name": "v0.8.0",
            "body": f"{rv.DRAFT_MARKER}\n\n## Summary\n\nPublished release.\n\n{rv.DRAFT_BODY_MARKER}\n",
        },
        {
            "draft": True,
            "tag_name": "v0.9.0",
            "body": f"{rv.DRAFT_MARKER}\n\n## Summary\n\nWrong tag draft.\n\n{rv.DRAFT_BODY_MARKER}\n",
        },
        {
            "draft": True,
            "tag_name": "v0.8.0",
            "body": f"{rv.DRAFT_MARKER}\n\n## Summary\n\nHighlights for v0.8.0.\n\n{rv.DRAFT_BODY_MARKER}\nauto",
        },
    ]
    monkeypatch.setattr(rv, "_github_token", lambda: "tok")
    monkeypatch.setattr(rv, "_github_request", lambda _url, _tok, **_kw: drafts)
    monkeypatch.setenv("RELEASE_CHANGELOG", "### Features\n\n- feat (#1) (@dev)")
    monkeypatch.setenv("RELEASE_CONTRIBUTORS", "@dev")

    out_path = tmp_path / "release_body.md"
    assert rv.main(["render-release-body", "--tag", "v0.8.0", "--output", str(out_path)]) == 0
    rendered = out_path.read_text(encoding="utf-8")
    assert "## Summary\n\nHighlights for v0.8.0.\n\n## What's Changed" in rendered
    assert "Wrong tag draft." not in rendered
    assert "`pip install inference-perf==0.8.0`" in rendered


# fetch_prs_for_range passes --first-parent to git log, records deleted PR 404/410s in non_pr_commits, and skips plain issues.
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

    def fake_request(url: str, _token: str | None, **_kwargs: object) -> object:
        if url.endswith("/issues/100"):
            return {
                "number": 100,
                "title": "feat: live PR",
                "user": {"login": "alice"},
                "labels": [{"name": "kind/feature"}],
                "pull_request": {"url": "https://api.github.com/repos/kubernetes-sigs/inference-perf/pulls/100"},
            }
        if url.endswith("/issues/1021"):
            raise urllib.error.HTTPError(url, 404, "Not Found", Message(), None)
        if url.endswith("/issues/1022"):
            raise urllib.error.HTTPError(url, 410, "Gone", Message(), None)
        if url.endswith("/issues/1023"):
            return {
                "number": 1023,
                "title": "Bug report issue, not a PR",
                "user": {"login": "bob"},
                "labels": [{"name": "kind/bug"}],
            }
        if url.endswith("/commits/ddddddd0000000/pulls"):
            return [
                {
                    "number": 2023,
                    "title": "fix: actual PR for issue 1023",
                    "user": {"login": "carol"},
                    "labels": [{"name": "kind/bug"}],
                }
            ]
        if "/commits/" in url and url.endswith("/pulls"):
            return []
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr(rv, "_git", fake_git)
    monkeypatch.setattr(rv, "_github_request", fake_request)

    prs, non_pr = rv.fetch_prs_for_range(tmp_path, "kubernetes-sigs/inference-perf", rv.Version(0, 7, 0), "HEAD", None)
    assert seen_git_args and "--first-parent" in seen_git_args[0]
    assert [pr.number for pr in prs] == [100, 2023]
    assert non_pr == [
        "bbbbbbb (Wait for readiness (#1021))",
        "ccccccc (Gone PR (#1022))",
    ]


# _fetch_prs_for_commit ignores 404/410/422 missing-commit responses, but re-raises 403/500 and network errors.
def test_fetch_prs_for_commit_propagates_api_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def make_http_error(code: int) -> object:
        def _fail(url: str, _token: str | None, **_kwargs: object) -> object:
            raise urllib.error.HTTPError(url, code, f"HTTP {code}", Message(), None)

        return _fail

    for ignorable in (404, 410, 422):
        monkeypatch.setattr(rv, "_github_request", make_http_error(ignorable))
        assert rv._fetch_prs_for_commit("kubernetes-sigs/inference-perf", "deadbeef", None, set()) == []

    for fatal in (403, 500):
        monkeypatch.setattr(rv, "_github_request", make_http_error(fatal))
        with pytest.raises(urllib.error.HTTPError):
            rv._fetch_prs_for_commit("kubernetes-sigs/inference-perf", "deadbeef", None, set())

    def _fail_url(_url: str, _token: str | None, **_kwargs: object) -> object:
        raise urllib.error.URLError("timeout")

    monkeypatch.setattr(rv, "_github_request", _fail_url)
    with pytest.raises(urllib.error.URLError):
        rv._fetch_prs_for_commit("kubernetes-sigs/inference-perf", "deadbeef", None, set())


# Dynamic pyproject.toml version (setuptools-scm) is detected and allows verify_tag without static artifact mismatches.
def test_has_dynamic_version_and_verify_tag_without_static_artifacts() -> None:
    assert rv.has_dynamic_version('[project]\nname = "inference-perf"\ndynamic = ["version"]\n') is True
    assert rv.has_dynamic_version('[project]\nname = "inference-perf"\nversion = "0.7.1"\n') is False
    ev = rv.evaluate_release(rv.Version(0, 8, 0), [_pr(1200, rv.KIND_FEATURE)], rv.PackagingDiff())
    assert rv.verify_tag(rv.Version(0, 9, 0), ev, None, on_release_branch=False) == []


# Branch-scoped Draft Release markers isolate main from release-v0.8 drafts while still matching legacy main drafts.
def test_branch_scoped_draft_markers_isolate_main_and_release_branches() -> None:
    main_body = rv.merge_draft_body(None, "## Release Plan\nmain\n", target_branch="main")
    patch_body = rv.merge_draft_body(None, "## Release Plan\npatch\n", target_branch="release-v0.8")
    assert rv.is_managed_draft_for_branch(main_body, "main") is True
    assert rv.is_managed_draft_for_branch(main_body, "release-v0.8") is False
    assert rv.is_managed_draft_for_branch(patch_body, "release-v0.8") is True
    assert rv.is_managed_draft_for_branch(patch_body, "main") is False

    legacy_body = f"{rv.DRAFT_MARKER}\n\n## Summary\n\nLegacy note.\n\n{rv.DRAFT_BODY_MARKER}\nold\n"
    assert rv.is_managed_draft_for_branch(legacy_body, "main") is True
    assert rv.is_managed_draft_for_branch(legacy_body, "release-v0.8") is False
    assert rv.extract_draft_summary(legacy_body) == "## Summary\n\nLegacy note."


# check_ci_green requires the latest run per required workflow to succeed, accepting reruns and flagging missing or failed jobs.
def test_check_ci_green_evaluates_latest_workflow_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    all_green = {
        "workflow_runs": [
            {"id": 10, "name": "Unit Tests", "status": "completed", "conclusion": "failure"},
            {"id": 20, "name": "Unit Tests", "status": "completed", "conclusion": "success"},
            {"id": 21, "name": "Python Linting and Type Checks", "status": "completed", "conclusion": "success"},
            {"id": 22, "name": "Code Coverage", "status": "completed", "conclusion": "success"},
            {"id": 23, "name": "E2E Test on change", "status": "completed", "conclusion": "success"},
        ]
    }
    monkeypatch.setattr(rv, "_github_request", lambda _url, _tok: all_green)
    assert rv.check_ci_green("kubernetes-sigs/inference-perf", "abcdef1234567", "tok") == []

    missing_and_failed = {
        "workflow_runs": [
            {"id": 20, "name": "Unit Tests", "status": "completed", "conclusion": "failure"},
            {"id": 21, "name": "Python Linting and Type Checks", "status": "in_progress", "conclusion": None},
            {"id": 22, "name": "Code Coverage", "status": "completed", "conclusion": "success"},
        ]
    }
    monkeypatch.setattr(rv, "_github_request", lambda _url, _tok: missing_and_failed)
    errors = rv.check_ci_green("kubernetes-sigs/inference-perf", "abcdef1234567", "tok")
    assert any("Unit Tests" in e and "not green" in e for e in errors)
    assert any("Python Linting and Type Checks" in e and "not green" in e for e in errors)
    assert any("E2E Test on change" in e and "no run" in e for e in errors)


# check_no_critical_bugs blocks on open priority/critical-urgent issues while ignoring pull requests with that label.
def test_check_no_critical_bugs_ignores_prs_and_blocks_open_issues(monkeypatch: pytest.MonkeyPatch) -> None:
    only_pr = [{"number": 999, "title": "fix crash", "pull_request": {"url": "https://api.github.com/..."}}]
    monkeypatch.setattr(rv, "_github_request", lambda _url, _tok: only_pr)
    assert rv.check_no_critical_bugs("kubernetes-sigs/inference-perf", "tok") == []

    with_issue = [
        *only_pr,
        {"number": 913, "title": "Run exits clean with missing requests"},
    ]
    monkeypatch.setattr(rv, "_github_request", lambda _url, _tok: with_issue)
    errors = rv.check_no_critical_bugs("kubernetes-sigs/inference-perf", "tok")
    assert len(errors) == 1
    assert "#913" in errors[0]


# check-ready resolves minor on main (create_release_branch=true), patch on release-v0.8 (false), and blocks on red CI or bad branch.
def test_cmd_check_ready_handles_minor_patch_and_blockers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    minor_ev = rv.evaluate_release(rv.Version(0, 7, 1), [_pr(957, rv.KIND_FEATURE)], rv.PackagingDiff())
    minor_plan = rv.PlanResult(
        previous_tag="v0.7.1", head="abcdef1234567", evaluation=minor_ev, prs=[_pr(957, rv.KIND_FEATURE)]
    )
    monkeypatch.setattr(rv, "_git", lambda _root, *_args: "abcdef1234567\n")
    monkeypatch.setattr(rv, "build_plan", lambda *_args, **_kwargs: minor_plan)
    monkeypatch.setattr(
        rv,
        "_git_show_optional",
        lambda _root, _rev, path: (
            '[project]\nname = "inference-perf"\ndynamic = ["version"]\n' if path == rv.PYPROJECT_PATH else None
        ),
    )
    monkeypatch.setattr(rv, "check_no_critical_bugs", lambda *_args: [])
    monkeypatch.setattr(rv, "check_ci_green", lambda *_args: [])

    out_main = tmp_path / "out_main.txt"
    assert rv.main(["check-ready", "--branch", "main", "--github-output", str(out_main)]) == 0
    written = dict(line.split("=", 1) for line in out_main.read_text(encoding="utf-8").splitlines())
    assert written["target_tag"] == "v0.8.0"
    assert written["create_release_branch"] == "true"
    assert written["release_branch"] == "release-v0.8"

    # Patch cut from release-v0.8 produces v0.8.1 and does not create a new release branch.
    patch_ev = rv.evaluate_release(rv.Version(0, 8, 0), [_pr(1200, rv.KIND_BUG)], rv.PackagingDiff())
    patch_plan = rv.PlanResult(previous_tag="v0.8.0", head="abcdef1234567", evaluation=patch_ev, prs=[_pr(1200, rv.KIND_BUG)])
    monkeypatch.setattr(rv, "build_plan", lambda *_args, **_kwargs: patch_plan)
    out_patch = tmp_path / "out_patch.txt"
    assert rv.main(["check-ready", "--branch", "release-v0.8", "--github-output", str(out_patch)]) == 0
    written_patch = dict(line.split("=", 1) for line in out_patch.read_text(encoding="utf-8").splitlines())
    assert written_patch["target_tag"] == "v0.8.1"
    assert written_patch["create_release_branch"] == "false"

    # Unsupported branch or red CI blocks the cut.
    assert rv.main(["check-ready", "--branch", "feature/foo"]) == 1
    assert "unsupported branch" in capsys.readouterr().err

    monkeypatch.setattr(rv, "check_ci_green", lambda *_args: ["Required CI workflow 'Unit Tests' is not green."])
    assert rv.main(["check-ready", "--branch", "release-v0.8"]) == 1
    assert "Unit Tests" in capsys.readouterr().err
