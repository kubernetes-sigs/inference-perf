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

import subprocess
from pathlib import Path

import yaml

WORKFLOWS_DIR = Path(__file__).resolve().parents[1] / ".github" / "workflows"


# Reads a workflow YAML file and returns the parsed top-level mapping.
def _load_workflow(name: str) -> dict[str, object]:
    loaded = yaml.safe_load((WORKFLOWS_DIR / name).read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


# Returns the `run` script string of the named step inside the named job.
def _step_run(workflow: dict[str, object], job_name: str, step_name: str) -> str:
    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict)
    job = jobs.get(job_name)
    assert isinstance(job, dict)
    steps = job.get("steps")
    assert isinstance(steps, list)
    for step in steps:
        if isinstance(step, dict) and step.get("name") == step_name:
            run = step.get("run")
            assert isinstance(run, str)
            return run
    raise AssertionError(f"Step {step_name!r} not found in job {job_name!r}")


# Runs the `Determine Version and Tags` bash script from publish-on-change.yml with
# GitHub expressions replaced and returns the key/value pairs written to GITHUB_OUTPUT.
def _run_get_version(tmp_path: Path, event_name: str, chart_version: str) -> dict[str, str]:
    workflow = _load_workflow("publish-on-change.yml")
    script = _step_run(workflow, "version", "Determine Version and Tags")
    script = script.replace("${{ github.event_name }}", event_name).replace("${{ inputs.chart_version }}", chart_version)
    output_file = tmp_path / "github_output"
    output_file.touch()
    # Stub git so the test never depends on repository tags or HEAD.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    git_stub = bin_dir / "git"
    git_stub.write_text('#!/usr/bin/env bash\nif [[ "$1" == "rev-parse" ]]; then echo abc1234; else echo v0.7.1; fi\n')
    git_stub.chmod(0o755)
    subprocess.run(
        ["bash", "-eo", "pipefail", "-c", script],
        check=True,
        env={"PATH": f"{bin_dir}:/usr/bin:/bin", "GITHUB_OUTPUT": str(output_file)},
    )
    pairs: dict[str, str] = {}
    for line in output_file.read_text(encoding="utf-8").splitlines():
        key, value = line.split("=", 1)
        pairs[key] = value
    return pairs


# A push to main produces SHA and main Docker tags without :latest and sets TAG_LATEST=false.
def test_publish_on_change_push_does_not_tag_latest(tmp_path: Path) -> None:
    out = _run_get_version(tmp_path, event_name="push", chart_version="")
    tags = out["DOCKER_TAGS"].split(",")
    assert "quay.io/inference-perf/inference-perf:abc1234" in tags
    assert "quay.io/inference-perf/inference-perf:main" in tags
    assert "quay.io/inference-perf/inference-perf:latest" not in tags
    assert out["CHART_VERSION"] == "0.7.1-abc1234"
    assert out["TAG_LATEST"] == "false"


# A manual dispatch without chart_version behaves like a dev build and never moves :latest.
def test_publish_on_change_dispatch_without_version_does_not_tag_latest(tmp_path: Path) -> None:
    out = _run_get_version(tmp_path, event_name="workflow_dispatch", chart_version="")
    assert "quay.io/inference-perf/inference-perf:latest" not in out["DOCKER_TAGS"].split(",")
    assert out["TAG_LATEST"] == "false"


# A manual dispatch with an explicit chart_version still tags Docker and Helm as :latest.
def test_publish_on_change_dispatch_with_version_tags_latest(tmp_path: Path) -> None:
    out = _run_get_version(tmp_path, event_name="workflow_dispatch", chart_version="1.2.3")
    tags = out["DOCKER_TAGS"].split(",")
    assert tags == [
        "quay.io/inference-perf/inference-perf:1.2.3",
        "quay.io/inference-perf/inference-perf:latest",
    ]
    assert out["CHART_VERSION"] == "1.2.3"
    assert out["TAG_LATEST"] == "true"


# The helm-chart job wires version.outputs.tag_latest and guards `helm registry copy ... :latest` behind it.
def test_publish_on_change_helm_chart_guards_latest_copy() -> None:
    workflow = _load_workflow("publish-on-change.yml")
    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict)
    version_job = jobs.get("version")
    assert isinstance(version_job, dict)
    outputs = version_job.get("outputs")
    assert isinstance(outputs, dict)
    assert outputs.get("tag_latest") == "${{ steps.get_version.outputs.TAG_LATEST }}"

    helm_script = _step_run(workflow, "helm-chart", "Push Helm chart to OCI registry")
    assert 'TAG_LATEST="${{ needs.version.outputs.tag_latest }}"' in helm_script
    assert 'if [[ "$TAG_LATEST" == "true" ]]; then' in helm_script


# The release workflow strips the v prefix for pip install while keeping the v-prefixed tag for Docker images.
def test_publish_on_release_strips_v_prefix_for_pip_install(tmp_path: Path) -> None:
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

    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict)
    release_job = jobs.get("build-and-publish")
    assert isinstance(release_job, dict)
    steps = release_job.get("steps")
    assert isinstance(steps, list)
    release_step = next(s for s in steps if isinstance(s, dict) and s.get("name") == "Create GitHub Release")
    step_with = release_step.get("with")
    assert isinstance(step_with, dict)
    body = step_with.get("body")
    assert isinstance(body, str)
    assert "`pip install inference-perf==${{ env.PYTHON_VERSION }}`" in body
    assert "`${{ env.IMAGE_NAME }}:${{ env.RELEASE_VERSION }}`" in body


# deploy/manifests.yaml and the live-test runner both default to :main so checkouts of main
# do not run an older release image against newer config fields, and _TEMPLATE_IMAGE matches
# the manifest image so runner.py can substitute custom --image values.
def test_manifest_and_live_runner_use_main_image() -> None:
    repo_root = WORKFLOWS_DIR.parents[1]
    manifest = (repo_root / "deploy" / "manifests.yaml").read_text(encoding="utf-8")
    runner = (repo_root / "tests" / "optional" / "harness" / "runner.py").read_text(encoding="utf-8")
    expected = "quay.io/inference-perf/inference-perf:main"
    assert f"image: {expected}" in manifest
    assert f'DEFAULT_IMAGE = "{expected}"' in runner
    assert f'_TEMPLATE_IMAGE = "{expected}"' in runner
