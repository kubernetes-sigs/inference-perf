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
"""Behavioral and structural tests for .github/workflows/merge_gate.yml."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
MERGE_GATE_PATH = WORKFLOWS_DIR / "merge_gate.yml"

REQUIRED_WORKFLOWS = [
    "Unit Tests",
    "Code Coverage",
    "Python Linting and Type Checks",
    "E2E Test on change",
]

NODE_HARNESS = r"""
const fs = require('fs');
const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
const calls = [];
const logs = [];

const makeError = (status) => Object.assign(new Error(`HTTP ${status}`), { status });

const github = {
  paginate: async (fn, params) => fn(params),
  rest: {
    pulls: {
      list: async (params) => {
        calls.push({ op: 'pulls.list', params });
        return payload.prs || [];
      },
    },
    actions: {
      listWorkflowRunsForRepo: async (params) => {
        calls.push({ op: 'actions.listWorkflowRunsForRepo', params });
        return payload.runs || [];
      },
    },
    issues: {
      addLabels: async (params) => {
        calls.push({ op: 'issues.addLabels', params });
      },
      removeLabel: async (params) => {
        calls.push({ op: 'issues.removeLabel', params });
        if (payload.removeLabelErrorStatus !== undefined && payload.removeLabelErrorStatus !== null) {
          throw makeError(payload.removeLabelErrorStatus);
        }
      },
    },
  },
};

const core = {
  info: (msg) => logs.push(String(msg)),
};

const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;

(async () => {
  const fn = new AsyncFunction('github', 'context', 'core', payload.script);
  await fn(github, payload.context, core);
  process.stdout.write(JSON.stringify({ calls, logs }));
})().catch((err) => {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""


@dataclass(frozen=True)
class ApiCall:
    op: str
    params: dict[str, object]


@dataclass(frozen=True)
class ScriptResult:
    calls: list[ApiCall]
    logs: list[str]


def _as_dict(value: object) -> dict[object, object]:
    assert isinstance(value, dict), f"expected dict, got {type(value).__name__}"
    return value


def _as_str_dict(value: object) -> dict[str, object]:
    raw = _as_dict(value)
    result: dict[str, object] = {}
    for k, v in raw.items():
        assert isinstance(k, str), f"expected str key, got {type(k).__name__}"
        result[k] = v
    return result


def _as_list(value: object) -> list[object]:
    assert isinstance(value, list), f"expected list, got {type(value).__name__}"
    return value


def _load_merge_gate_workflow() -> dict[object, object]:
    loaded: object = yaml.safe_load(MERGE_GATE_PATH.read_text(encoding="utf-8"))
    return _as_dict(loaded)


def _extract_gate_script() -> str:
    workflow = _load_merge_gate_workflow()
    jobs = _as_dict(workflow.get("jobs"))
    gate = _as_dict(jobs.get("gate"))
    steps = _as_list(gate.get("steps"))
    assert steps, "gate job must define at least one step"
    first_step = _as_dict(steps[0])
    step_with = _as_dict(first_step.get("with"))
    script = step_with.get("script")
    assert isinstance(script, str) and script.strip(), "gate step must provide a non-empty script"
    return script


def _run_gate_script(
    context: dict[str, object],
    *,
    prs: list[dict[str, object]] | None = None,
    runs: list[dict[str, object]] | None = None,
    remove_label_error_status: int | None = None,
    check: bool = True,
) -> tuple[subprocess.CompletedProcess[str], ScriptResult | None]:
    node_bin = shutil.which("node")
    assert node_bin is not None
    payload: dict[str, object] = {
        "script": _extract_gate_script(),
        "context": context,
        "prs": prs if prs is not None else [],
        "runs": runs if runs is not None else [],
        "removeLabelErrorStatus": remove_label_error_status,
    }
    proc = subprocess.run(
        [node_bin, "-e", NODE_HARNESS],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=False,
    )
    if check:
        assert proc.returncode == 0, f"node exited with {proc.returncode}: {proc.stderr}"
    if proc.returncode != 0:
        return proc, None
    parsed = _as_str_dict(json.loads(proc.stdout))
    raw_calls = _as_list(parsed.get("calls"))
    calls: list[ApiCall] = []
    for item in raw_calls:
        entry = _as_str_dict(item)
        op = entry.get("op")
        assert isinstance(op, str)
        calls.append(ApiCall(op=op, params=_as_str_dict(entry.get("params"))))
    raw_logs = _as_list(parsed.get("logs"))
    logs: list[str] = []
    for msg in raw_logs:
        assert isinstance(msg, str)
        logs.append(msg)
    return proc, ScriptResult(calls=calls, logs=logs)


def _pr(number: int, head_sha: str, labels: list[str] | None = None) -> dict[str, object]:
    return {
        "number": number,
        "head": {"sha": head_sha},
        "labels": [{"name": name} for name in (labels or [])],
    }


def _run(
    name: str,
    *,
    event: str = "pull_request",
    status: str = "completed",
    conclusion: str | None = "success",
    created_at: str = "2026-12-18T10:00:00Z",
) -> dict[str, object]:
    return {
        "name": name,
        "event": event,
        "status": status,
        "conclusion": conclusion,
        "created_at": created_at,
    }


def _all_green_runs() -> list[dict[str, object]]:
    return [_run(name) for name in REQUIRED_WORKFLOWS]


def _workflow_run_context(head_sha: str) -> dict[str, object]:
    return {
        "eventName": "workflow_run",
        "repo": {"owner": "kubernetes-sigs", "repo": "inference-perf"},
        "payload": {"workflow_run": {"head_sha": head_sha}},
    }


def _pull_request_target_context(pr_number: int, head_sha: str) -> dict[str, object]:
    return {
        "eventName": "pull_request_target",
        "repo": {"owner": "kubernetes-sigs", "repo": "inference-perf"},
        "payload": {"pull_request": {"number": pr_number, "head": {"sha": head_sha}}},
    }


def test_required_workflows_match_triggers_and_workflow_files() -> None:
    workflow = _load_merge_gate_workflow()
    on_block = _as_dict(workflow.get("on") if "on" in workflow else workflow.get(True))
    workflow_run = _as_dict(on_block.get("workflow_run"))
    trigger_workflows = _as_list(workflow_run.get("workflows"))
    trigger_names = [item for item in trigger_workflows if isinstance(item, str)]
    assert len(trigger_names) == len(trigger_workflows)

    script = _extract_gate_script()
    match = re.search(r"const REQUIRED_WORKFLOWS = \[(.*?)\];", script, re.DOTALL)
    assert match is not None, "REQUIRED_WORKFLOWS constant not found in merge_gate.yml script"
    script_names = re.findall(r"'([^']+)'", match.group(1))
    assert script_names == trigger_names

    repo_workflow_names: set[str] = set()
    for path in sorted(WORKFLOWS_DIR.glob("*.y*ml")):
        loaded: object = yaml.safe_load(path.read_text(encoding="utf-8"))
        wf = _as_dict(loaded)
        wf_name = wf.get("name")
        if isinstance(wf_name, str):
            repo_workflow_names.add(wf_name)
    for name in script_names:
        assert name in repo_workflow_names, f"required workflow {name!r} does not match any workflow name"


def test_merge_gate_serializes_by_head_sha_without_cancelling() -> None:
    workflow = _load_merge_gate_workflow()
    concurrency = _as_dict(workflow.get("concurrency"))
    assert concurrency.get("cancel-in-progress") is False
    group = concurrency.get("group")
    assert isinstance(group, str)
    assert "github.event.pull_request.head.sha" in group
    assert "github.event.workflow_run.head_sha" in group


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required to execute actions/github-script")
def test_pull_request_target_adds_gate_label() -> None:
    _, result = _run_gate_script(_pull_request_target_context(42, "sha-pr"))
    assert result is not None
    assert result.calls == [
        ApiCall(
            op="issues.addLabels",
            params={
                "owner": "kubernetes-sigs",
                "repo": "inference-perf",
                "issue_number": 42,
                "labels": ["do-not-merge"],
            },
        )
    ]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required to execute actions/github-script")
def test_workflow_run_with_no_matching_open_pr_is_noop() -> None:
    _, result = _run_gate_script(
        _workflow_run_context("sha-target"),
        prs=[_pr(10, "sha-other", labels=[])],
        runs=[],
    )
    assert result is not None
    assert [c.op for c in result.calls] == ["pulls.list"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required to execute actions/github-script")
def test_workflow_run_adds_missing_label_when_required_workflow_has_no_pr_run() -> None:
    runs = [
        _run("Unit Tests"),
        _run("Code Coverage"),
        _run("Python Linting and Type Checks"),
        _run("E2E Test on change", event="push"),
    ]
    _, result = _run_gate_script(
        _workflow_run_context("sha-target"),
        prs=[_pr(11, "sha-target", labels=[]), _pr(12, "sha-other", labels=[])],
        runs=runs,
    )
    assert result is not None
    add_calls = [c for c in result.calls if c.op == "issues.addLabels"]
    assert add_calls == [
        ApiCall(
            op="issues.addLabels",
            params={
                "owner": "kubernetes-sigs",
                "repo": "inference-perf",
                "issue_number": 11,
                "labels": ["do-not-merge"],
            },
        )
    ]
    assert not any(c.op == "issues.removeLabel" for c in result.calls)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required to execute actions/github-script")
def test_workflow_run_adds_missing_label_when_required_workflow_in_progress() -> None:
    runs = [
        _run("Unit Tests"),
        _run("Code Coverage", status="in_progress", conclusion=None),
        _run("Python Linting and Type Checks"),
        _run("E2E Test on change"),
    ]
    _, result = _run_gate_script(
        _workflow_run_context("sha-target"),
        prs=[_pr(21, "sha-target", labels=["kind/bug"])],
        runs=runs,
    )
    assert result is not None
    add_calls = [c for c in result.calls if c.op == "issues.addLabels"]
    assert len(add_calls) == 1
    assert add_calls[0].params["issue_number"] == 21
    assert add_calls[0].params["labels"] == ["do-not-merge"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required to execute actions/github-script")
def test_workflow_run_adds_missing_label_when_latest_run_failed_after_earlier_success() -> None:
    runs = [
        _run("Unit Tests", conclusion="success", created_at="2026-12-18T10:00:00Z"),
        _run("Unit Tests", conclusion="failure", created_at="2026-12-18T10:05:00Z"),
        _run("Code Coverage"),
        _run("Python Linting and Type Checks"),
        _run("E2E Test on change"),
    ]
    _, result = _run_gate_script(
        _workflow_run_context("sha-target"),
        prs=[_pr(31, "sha-target", labels=[])],
        runs=runs,
    )
    assert result is not None
    add_calls = [c for c in result.calls if c.op == "issues.addLabels"]
    assert len(add_calls) == 1
    assert add_calls[0].params["issue_number"] == 31


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required to execute actions/github-script")
def test_workflow_run_keeps_existing_label_without_duplicate_api_call() -> None:
    runs = [
        _run("Unit Tests"),
        _run("Code Coverage", status="in_progress", conclusion=None),
        _run("Python Linting and Type Checks"),
        _run("E2E Test on change"),
    ]
    _, result = _run_gate_script(
        _workflow_run_context("sha-target"),
        prs=[_pr(41, "sha-target", labels=["do-not-merge"])],
        runs=runs,
    )
    assert result is not None
    assert not any(c.op in {"issues.addLabels", "issues.removeLabel"} for c in result.calls)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required to execute actions/github-script")
def test_workflow_run_removes_label_when_all_required_workflows_succeed() -> None:
    _, result = _run_gate_script(
        _workflow_run_context("sha-target"),
        prs=[
            _pr(51, "sha-target", labels=["do-not-merge", "kind/bug"]),
            _pr(52, "sha-target", labels=["kind/bug"]),
            _pr(53, "sha-other", labels=["do-not-merge"]),
        ],
        runs=_all_green_runs(),
    )
    assert result is not None
    remove_calls = [c for c in result.calls if c.op == "issues.removeLabel"]
    assert remove_calls == [
        ApiCall(
            op="issues.removeLabel",
            params={
                "owner": "kubernetes-sigs",
                "repo": "inference-perf",
                "issue_number": 51,
                "name": "do-not-merge",
            },
        )
    ]
    assert not any(c.op == "issues.addLabels" for c in result.calls)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required to execute actions/github-script")
def test_workflow_run_remove_label_ignores_404_and_propagates_other_errors() -> None:
    _, ok_result = _run_gate_script(
        _workflow_run_context("sha-target"),
        prs=[_pr(61, "sha-target", labels=["do-not-merge"])],
        runs=_all_green_runs(),
        remove_label_error_status=404,
    )
    assert ok_result is not None

    fail_proc, fail_result = _run_gate_script(
        _workflow_run_context("sha-target"),
        prs=[_pr(61, "sha-target", labels=["do-not-merge"])],
        runs=_all_green_runs(),
        remove_label_error_status=500,
        check=False,
    )
    assert fail_proc.returncode != 0
    assert fail_result is None
