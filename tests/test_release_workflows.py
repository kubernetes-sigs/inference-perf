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
"""Checks for release and dev-publish GitHub Actions workflow tagging."""

import ast
import re
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOWS_DIR = Path(__file__).resolve().parents[1] / ".github" / "workflows"
REPO_ROOT = WORKFLOWS_DIR.parents[1]
_ALLOWED_MANIFEST_IMAGE = re.compile(
    r"^quay\.io/inference-perf/inference-perf:(main|v\d+\.\d+\.\d+(-[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?)$"
)


# Reads a workflow YAML file and returns the parsed top-level mapping.
def _load_workflow(name: str) -> dict[str, object]:
    loaded = yaml.safe_load((WORKFLOWS_DIR / name).read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


# Returns the named step mapping inside the named job.
def _step(workflow: dict[str, object], job_name: str, step_name: str) -> dict[str, object]:
    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict)
    job = jobs.get(job_name)
    assert isinstance(job, dict)
    steps = job.get("steps")
    assert isinstance(steps, list)
    for step in steps:
        if isinstance(step, dict) and step.get("name") == step_name:
            return step
    raise AssertionError(f"Step {step_name!r} not found in job {job_name!r}")


# Returns the `run` script string of the named step inside the named job.
def _step_run(workflow: dict[str, object], job_name: str, step_name: str) -> str:
    run = _step(workflow, job_name, step_name).get("run")
    assert isinstance(run, str)
    return run


# Runs the `Determine Version and Tags` bash script from publish-on-change.yml with inputs
# supplied through environment variables and returns the CompletedProcess plus GITHUB_OUTPUT pairs.
def _run_get_version(
    tmp_path: Path,
    event_name: str,
    chart_version: str,
    *,
    check: bool = True,
) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
    workflow = _load_workflow("publish-on-change.yml")
    script = _step_run(workflow, "version", "Determine Version and Tags")
    output_file = tmp_path / "github_output"
    output_file.touch()
    # Stub git so the test never depends on repository tags or HEAD.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    git_stub = bin_dir / "git"
    git_stub.write_text('#!/usr/bin/env bash\nif [[ "$1" == "rev-parse" ]]; then echo abc1234; else echo v0.7.1; fi\n')
    git_stub.chmod(0o755)
    result = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", script],
        check=check,
        capture_output=True,
        text=True,
        env={
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "GITHUB_OUTPUT": str(output_file),
            "EVENT_NAME": event_name,
            "INPUT_CHART_VERSION": chart_version,
        },
    )
    pairs: dict[str, str] = {}
    for line in output_file.read_text(encoding="utf-8").splitlines():
        key, value = line.split("=", 1)
        pairs[key] = value
    return result, pairs


# Reads the string literal assigned to a module-level constant in a Python source file.
def _module_str_constant(path: Path, name: str) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        return node.value.value
    raise AssertionError(f"String constant {name!r} not found in {path}")


# `Determine Version and Tags` receives workflow inputs via env vars instead of shell interpolation.
def test_publish_on_change_uses_env_for_inputs() -> None:
    workflow = _load_workflow("publish-on-change.yml")
    step = _step(workflow, "version", "Determine Version and Tags")
    step_env = step.get("env")
    assert isinstance(step_env, dict)
    assert step_env.get("EVENT_NAME") == "${{ github.event_name }}"
    assert step_env.get("INPUT_CHART_VERSION") == "${{ inputs.chart_version }}"
    run = step.get("run")
    assert isinstance(run, str)
    assert "${{ github.event_name }}" not in run
    assert "${{ inputs.chart_version }}" not in run


# A push to main produces SHA and main Docker tags without :latest and no TAG_LATEST output.
def test_publish_on_change_push_does_not_tag_latest(tmp_path: Path) -> None:
    _, out = _run_get_version(tmp_path, event_name="push", chart_version="")
    tags = out["DOCKER_TAGS"].split(",")
    assert tags == [
        "quay.io/inference-perf/inference-perf:abc1234",
        "quay.io/inference-perf/inference-perf:main",
    ]
    assert out["CHART_VERSION"] == "0.7.1-abc1234"
    assert out["APP_VERSION"] == "abc1234"
    assert "TAG_LATEST" not in out


# A manual dispatch without chart_version behaves like a dev build and never moves :latest.
def test_publish_on_change_dispatch_without_version_does_not_tag_latest(tmp_path: Path) -> None:
    _, out = _run_get_version(tmp_path, event_name="workflow_dispatch", chart_version="")
    assert "quay.io/inference-perf/inference-perf:latest" not in out["DOCKER_TAGS"].split(",")
    assert "TAG_LATEST" not in out


# A manual dispatch with a valid SemVer chart_version publishes only that version tag and never :latest.
@pytest.mark.parametrize("version", ["1.2.3", "1.2.3-rc.1"])
def test_publish_on_change_dispatch_with_version_does_not_tag_latest(tmp_path: Path, version: str) -> None:
    _, out = _run_get_version(tmp_path, event_name="workflow_dispatch", chart_version=version)
    assert out["DOCKER_TAGS"] == f"quay.io/inference-perf/inference-perf:{version}"
    assert out["CHART_VERSION"] == version
    assert out["APP_VERSION"] == version
    assert "TAG_LATEST" not in out


# Manual dispatch rejects literal "latest", v-prefixed tags, partial versions, build metadata, and shell input.
@pytest.mark.parametrize("bad_version", ["latest", "v1.2.3", "main", "1.2", "1.2.3+meta", "1.2.3;echo injected"])
def test_publish_on_change_rejects_invalid_chart_version(tmp_path: Path, bad_version: str) -> None:
    result, out = _run_get_version(tmp_path, event_name="workflow_dispatch", chart_version=bad_version, check=False)
    assert result.returncode != 0
    assert "invalid chart_version" in result.stderr
    assert out == {}


# The version job fetches full git history so `git describe --tags --abbrev=0` finds release tags.
def test_publish_on_change_version_checkout_fetches_full_history() -> None:
    workflow = _load_workflow("publish-on-change.yml")
    step = _step(workflow, "version", "Checkout code")
    step_with = step.get("with")
    assert isinstance(step_with, dict)
    assert step_with.get("fetch-depth") == 0


# Neither publishing workflow invokes the unsupported `helm registry copy` command.
@pytest.mark.parametrize("name", ["publish-on-change.yml", "publish-on-release.yml"])
def test_workflows_have_no_helm_registry_copy(name: str) -> None:
    text = (WORKFLOWS_DIR / name).read_text(encoding="utf-8")
    assert "helm registry copy" not in text


# publish-on-change.yml carries no redundant TAG_LATEST / tag_latest wiring after removing the Helm copy step.
def test_publish_on_change_has_no_tag_latest_wiring() -> None:
    text = (WORKFLOWS_DIR / "publish-on-change.yml").read_text(encoding="utf-8")
    assert "TAG_LATEST" not in text
    assert "tag_latest" not in text


# The helm-chart job in publish-on-change.yml pushes only the packaged chart version.
def test_publish_on_change_helm_chart_pushes_versioned_chart_only(tmp_path: Path) -> None:
    workflow = _load_workflow("publish-on-change.yml")
    script = _step_run(workflow, "helm-chart", "Push Helm chart to OCI registry")
    script = (
        script.replace("${{ secrets.QUAY_PASSWORD }}", "dummy")
        .replace("${{ secrets.QUAY_USERNAME }}", "dummy")
        .replace("${{ needs.version.outputs.chart_version }}", "0.7.1-abc1234")
    )
    calls_file = tmp_path / "helm_calls"
    calls_file.touch()
    bin_dir = tmp_path / "helm_bin"
    bin_dir.mkdir()
    helm_stub = bin_dir / "helm"
    helm_stub.write_text('#!/usr/bin/env bash\necho "$*" >> "$HELM_CALLS_FILE"\n')
    helm_stub.chmod(0o755)
    subprocess.run(
        ["bash", "-eo", "pipefail", "-c", script],
        check=True,
        env={"PATH": f"{bin_dir}:/usr/bin:/bin", "HELM_CALLS_FILE": str(calls_file)},
    )
    calls = calls_file.read_text(encoding="utf-8").splitlines()
    assert "push helm-releases/inference-perf-0.7.1-abc1234.tgz oci://quay.io/inference-perf/charts" in calls
    assert not any(call.startswith("registry copy ") for call in calls)


# The release workflow strips the v prefix for pip install and helm --version while keeping v-prefixed Docker tags.
def test_publish_on_release_sets_pip_and_helm_versions(tmp_path: Path) -> None:
    workflow = _load_workflow("publish-on-release.yml")
    set_env_script = _step_run(workflow, "build-and-publish", "Set env variable for tag name")
    env_file = tmp_path / "github_env"
    env_file.touch()
    subprocess.run(
        ["bash", "-eo", "pipefail", "-c", set_env_script],
        check=True,
        env={"PATH": "/usr/bin:/bin", "GITHUB_REF": "refs/tags/v0.7.1", "GITHUB_ENV": str(env_file)},
    )
    env_pairs = dict(line.split("=", 1) for line in env_file.read_text(encoding="utf-8").splitlines())
    assert env_pairs["RELEASE_VERSION"] == "v0.7.1"
    assert env_pairs["PYTHON_VERSION"] == "0.7.1"
    assert env_pairs["CHART_VERSION"] == "0.7.1"

    release_step = _step(workflow, "build-and-publish", "Create GitHub Release")
    step_with = release_step.get("with")
    assert isinstance(step_with, dict)
    body = step_with.get("body")
    assert isinstance(body, str)
    assert "`${{ env.IMAGE_NAME }}:${{ env.RELEASE_VERSION }}`" in body
    assert "`pip install inference-perf==${{ env.PYTHON_VERSION }}`" in body
    assert (
        "`helm install inference-perf oci://quay.io/inference-perf/charts/inference-perf --version ${{ env.CHART_VERSION }}`"
        in body
    )


# deploy/manifests.yaml and runner.py's DEFAULT_IMAGE and _TEMPLATE_IMAGE must stay identical and
# point either to :main (on main) or a pinned :vX.Y.Z tag (on a release branch), never :latest.
def test_manifest_and_live_runner_use_compatible_matching_image() -> None:
    manifest = yaml.safe_load((REPO_ROOT / "deploy" / "manifests.yaml").read_text(encoding="utf-8"))
    assert isinstance(manifest, dict)
    spec = manifest.get("spec")
    assert isinstance(spec, dict)
    template = spec.get("template")
    assert isinstance(template, dict)
    pod_spec = template.get("spec")
    assert isinstance(pod_spec, dict)
    containers = pod_spec.get("containers")
    assert isinstance(containers, list) and len(containers) == 1
    container = containers[0]
    assert isinstance(container, dict)
    manifest_image = container.get("image")
    assert isinstance(manifest_image, str)

    runner_path = REPO_ROOT / "tests" / "optional" / "harness" / "runner.py"
    default_image = _module_str_constant(runner_path, "DEFAULT_IMAGE")
    template_image = _module_str_constant(runner_path, "_TEMPLATE_IMAGE")

    assert manifest_image == default_image == template_image
    assert _ALLOWED_MANIFEST_IMAGE.match(manifest_image), f"unexpected image tag: {manifest_image}"
