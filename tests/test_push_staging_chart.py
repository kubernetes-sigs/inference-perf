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
"""scripts/push_staging_chart.sh, run against stub helm and gcloud commands."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "push_staging_chart.sh"
STAGING = "us-central1-docker.pkg.dev/k8s-staging-images/inference-perf"
GIT_TAG = "v20261218-v0.7.1-25-g1039d7d"

# Records each call and, for `package`, the values.yaml it was given.
STUB_HELM = """#!{python}
import json, os, pathlib, sys
args = sys.argv[1:]
log = pathlib.Path(os.environ["STUB_LOG"])
call = {{"args": args}}
if args[0] == "package":
    call["values"] = (pathlib.Path(args[1]) / "values.yaml").read_text()
    version = args[args.index("--version") + 1]
    (pathlib.Path(args[args.index("-d") + 1]) / f"inference-perf-{{version}}.tgz").write_text("")
if args[:2] == ["registry", "login"]:
    call["password"] = sys.stdin.read().strip()
with log.open("a") as f:
    f.write(json.dumps(call) + "\\n")
"""


def run_script(tmp_path: Path, ref: str) -> list[dict[str, object]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    helm = bin_dir / "helm"
    helm.write_text(STUB_HELM.format(python=sys.executable))
    gcloud = bin_dir / "gcloud"
    gcloud.write_text("#!/bin/sh\necho test-token\n")
    for stub in (helm, gcloud):
        stub.chmod(0o755)
    log = tmp_path / "calls.jsonl"
    env = dict(
        os.environ,
        PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        HELM=str(helm),
        STUB_LOG=str(log),
        STAGING_REGISTRY=STAGING,
        GIT_TAG=GIT_TAG,
        PULL_BASE_REF=ref,
    )
    subprocess.run(["bash", str(SCRIPT)], cwd=ROOT, env=env, check=True, capture_output=True, text=True)
    return [json.loads(line) for line in log.read_text().splitlines()]


def argv(call: dict[str, object]) -> list[str]:
    args = call["args"]
    assert isinstance(args, list)
    return [str(a) for a in args]


def chart_version() -> str:
    return str(yaml.safe_load((ROOT / "deploy" / "inference-perf" / "Chart.yaml").read_text())["version"])


@pytest.mark.parametrize(
    "ref, version, app_version, repository",
    [
        ("main", f"{chart_version()}-{GIT_TAG}", GIT_TAG, f"{STAGING}/inference-perf"),
        ("release-v1.0", f"{chart_version()}-{GIT_TAG}", GIT_TAG, f"{STAGING}/inference-perf"),
        ("v1.2.3", "1.2.3", "v1.2.3", "registry.k8s.io/inference-perf/inference-perf"),
        ("v1.0.0-rc.1", "1.0.0-rc.1", "v1.0.0-rc.1", "registry.k8s.io/inference-perf/inference-perf"),
    ],
)
def test_chart_version_and_image_follow_the_ref(
    tmp_path: Path, ref: str, version: str, app_version: str, repository: str
) -> None:
    values_before = (ROOT / "deploy" / "inference-perf" / "values.yaml").read_text()

    package, login, push = run_script(tmp_path, ref)

    args = argv(package)
    assert args[args.index("--version") + 1] == version
    assert args[args.index("--app-version") + 1] == app_version
    values = yaml.safe_load(str(package["values"]))
    assert values["job"]["image"] == {"repository": repository, "tag": ""}
    assert login == {
        "args": ["registry", "login", "us-central1-docker.pkg.dev", "--username", "oauth2accesstoken", "--password-stdin"],
        "password": "test-token",
    }
    command, chart, target = argv(push)
    assert (command, target) == ("push", f"oci://{STAGING}/charts")
    assert chart.endswith(f"/inference-perf-{version}.tgz")
    assert (ROOT / "deploy" / "inference-perf" / "values.yaml").read_text() == values_before


def test_missing_ref_fails_before_packaging(tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k != "PULL_BASE_REF"}
    env.update(STAGING_REGISTRY=STAGING, GIT_TAG=GIT_TAG, HELM="/nonexistent/helm")
    result = subprocess.run(["bash", str(SCRIPT)], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "PULL_BASE_REF" in result.stderr


def test_cloudbuild_pushes_image_and_chart_to_the_same_staging_repository() -> None:
    build = yaml.safe_load((ROOT / "cloudbuild.yaml").read_text())
    image_step, chart_step = build["steps"]
    staging = "us-central1-docker.pkg.dev/$PROJECT_ID/inference-perf"
    assert "--platform=linux/amd64,linux/arm64" in image_step["args"]
    assert f"--tag={staging}/inference-perf:$_GIT_TAG" in image_step["args"]
    assert chart_step["args"] == ["scripts/push_staging_chart.sh"]
    assert f"STAGING_REGISTRY={staging}" in chart_step["env"]
    assert "GIT_TAG=$_GIT_TAG" in chart_step["env"]
