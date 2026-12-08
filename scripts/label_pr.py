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
"""Label a pull request by what its diff does and check it against its kind.

Reads the pull request through the GitHub API as data: its description, labels,
commits and the bytes of its changed files. Nothing from the pull request is
checked out, imported or run, so this is safe under `pull_request_target`.
scripts/classify_changes.py says what the diff does. This script applies those
labels, posts the list of names as one comment it keeps up to date, and exits 1
when the pull request does not meet the conditions in #868. The kind on the pull
request is the one it is held to. A pull request that opens without a kind and
fixes one issue that has one is given that issue's kind, that one time.
"""

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

import classify_changes as cc

KINDS = ("kind/feature", "kind/bug", "kind/deprecation", "kind/api-change", "kind/cleanup", "kind/documentation")
DEPRECATION = "kind/deprecation"
API_CHANGE = "kind/api-change"
DOCS_ROOT = "docs/"

# `Fixes #N` and GitHub's other closing keywords finish the issue. `Part of #N` is one step of several.
LINK = re.compile(
    r"\b(?P<verb>close[sd]?|fix(?:e[sd])?|resolve[sd]?|part of):?\s+"
    r"(?:https://github\.com/(?P<repo>[\w.-]+/[\w.-]+)/issues/|#)(?P<number>\d+)\b",
    re.IGNORECASE,
)
RELEASE_NOTE = re.compile(r"```release-note[^\n]*\n(?P<text>.*?)```", re.DOTALL)
# a `/kind` line in a description is the author stating the kind. prow reads it and sets the label.
# only horizontal whitespace counts, so a bare `/kind` line never swallows text on the next line.
KIND_COMMAND = re.compile(r"^/kind[ \t]+\S", re.MULTILINE | re.IGNORECASE)

COMMENT_MARKER = "<!-- pr-category -->"
COMMENT_AUTHOR = "github-actions[bot]"
# GitHub rejects a comment over 65536 characters
REPORT_LIMIT = 60_000
NAMES_SHOWN = 5
# names come from the pull request. backticks could close a code block or inline code span, and
# control characters could hide text or break out of a numbered list item.
REPORT_UNSAFE = re.compile(r"[`\x00-\x08\x0b-\x1f\x7f]")
INLINE_UNSAFE = re.compile(r"[`\x00-\x1f\x7f]")


class ApiError(Exception):
    def __init__(self, status: int, path: str, detail: str) -> None:
        super().__init__(f"GitHub API {status} on {path}: {detail}")
        self.status = status


class Api(Protocol):
    """The GitHub REST calls this script makes, relative to one repository."""

    def get(self, path: str) -> object: ...
    def get_all(self, path: str) -> list[object]: ...
    def raw(self, path: str) -> bytes: ...
    def send(self, method: str, path: str, body: object = None) -> None: ...


class GitHubApi:
    def __init__(self, repo: str, token: str | None) -> None:
        self._root = f"https://api.github.com/repos/{repo}"
        self._token = token

    def _open(self, method: str, path: str, accept: str, body: object = None) -> bytes:
        headers = {"Accept": accept, "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "inference-perf-label-pr"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self._root + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                content: bytes = response.read()
                return content
        except urllib.error.HTTPError as e:
            raise ApiError(e.code, path, e.read().decode(errors="replace")[:300]) from e

    def get(self, path: str) -> object:
        result: object = json.loads(self._open("GET", path, "application/vnd.github+json"))
        return result

    def get_all(self, path: str) -> list[object]:
        items: list[object] = []
        page = 1
        while True:
            batch = self.get(f"{path}{'&' if '?' in path else '?'}per_page=100&page={page}")
            if not isinstance(batch, list):
                raise ApiError(200, path, "expected a list")
            items.extend(batch)
            if len(batch) < 100:
                return items
            page += 1

    def raw(self, path: str) -> bytes:
        return self._open("GET", path, "application/vnd.github.raw")

    def send(self, method: str, path: str, body: object = None) -> None:
        self._open(method, path, "application/vnd.github+json", body)


@dataclass(frozen=True)
class PullRequest:
    number: int
    body: str
    labels: tuple[str, ...]
    base_sha: str
    head_sha: str


@dataclass(frozen=True)
class Link:
    number: int
    closes: bool


@dataclass(frozen=True)
class Issue:
    number: int
    labels: tuple[str, ...]
    is_pull_request: bool


@dataclass(frozen=True)
class Copied:
    """A kind taken from the issue a pull request fixes."""

    kind: str
    issue: int


@dataclass
class Outcome:
    """What one run decided for one pull request."""

    number: int
    problems: list[str] = field(default_factory=list)
    add: list[str] = field(default_factory=list)
    remove: list[str] = field(default_factory=list)
    comment: str = ""


def dig(node: object, *keys: str) -> object:
    for key in keys:
        node = node.get(key) if isinstance(node, dict) else None
    return node


def text(node: object, *keys: str) -> str:
    value = dig(node, *keys)
    return value if isinstance(value, str) else ""


def label_names(node: object) -> tuple[str, ...]:
    labels = dig(node, "labels")
    return tuple(text(label, "name") for label in (labels if isinstance(labels, list) else []))


def kinds_of(labels: tuple[str, ...]) -> list[str]:
    return [label for label in labels if label in KINDS]


def find_links(body: str, repo: str) -> list[Link]:
    """The issues in this repository that a description says it fixes or is part of."""
    links: dict[int, bool] = {}
    for match in LINK.finditer(body):
        if (match["repo"] or repo).lower() != repo.lower():
            continue
        number = int(match["number"])
        links[number] = links.get(number, False) or match["verb"].lower() != "part of"
    return [Link(number, closes) for number, closes in links.items()]


def has_release_note(body: str) -> bool:
    match = RELEASE_NOTE.search(body)
    return match is not None and match["text"].strip().upper() not in ("", "NONE")


def shown(names: list[str]) -> str:
    more = f" and {len(names) - NAMES_SHOWN} more" if len(names) > NAMES_SHOWN else ""
    return ", ".join(f"`{INLINE_UNSAFE.sub('', name)}`" for name in names[:NAMES_SHOWN]) + more


def check_kind(kind: str, c: cc.Classification) -> list[str]:
    fields_added = [*c.config_fields.added, *c.report_fields.added]
    fields_changed = [*c.config_fields.altered, *c.config_fields.removed, *c.report_fields.altered, *c.report_fields.removed]
    if kind == "kind/feature":
        if not any(test.startswith(cc.E2E_ROOT) for test in c.tests.added):
            return ["`kind/feature` needs a new test under `e2e/` that shows what the feature does."]
    elif kind == "kind/bug":
        if not (c.tests.added or c.tests.altered):
            return ["`kind/bug` needs a new or changed test that fails without the fix."]
    elif kind == "kind/cleanup":
        problems = []
        pinned = [*c.tests.altered, *c.tests.removed, *c.helpers_changed, *c.data_changed]
        if c.source_changed and c.changes_pinned_behavior:
            problems.append(f"`kind/cleanup` changes `inference_perf/`, so it can't change existing tests: {shown(pinned)}.")
        if fields_added or fields_changed:
            names = shown([*fields_added, *fields_changed])
            problems.append(f"`kind/cleanup` can't add, change or remove a config or report field: {names}.")
        return problems
    elif kind == "kind/documentation":
        other = [p for p in c.paths if p in c.gate_paths or not (p.startswith(DOCS_ROOT) or p.endswith(".md"))]
        if other:
            return [
                f"`kind/documentation` only changes `docs/` and Markdown "
                f"(use `kind/cleanup` for code comments or docstrings). These are neither: {shown(other)}."
            ]
    elif kind == DEPRECATION:
        removed = [*c.config_fields.removed, *c.report_fields.removed]
        if removed:
            return [
                f"`kind/deprecation` keeps the old field working. This PR removes {shown(removed)}, which is `kind/api-change`."
            ]
    elif kind == API_CHANGE:
        existing_source_changed = any(u.startswith(cc.SOURCE_ROOT) for u in (*c.code.altered, *c.code.removed))
        if not (fields_changed or existing_source_changed or cc.PYPROJECT in c.paths):
            return [
                "`kind/api-change` breaks or removes an existing config field, CLI flag, report field, metric, or public API. "
                "This PR changes no existing source code, schema field, or `pyproject.toml`. "
                "A PR that only adds a field or new code is `kind/feature`."
            ]
    return []


def check_release_note(body: str, c: cc.Classification, kind: str = "") -> list[str]:
    if has_release_note(body):
        return []
    if kind == DEPRECATION:
        return [
            "`kind/deprecation` needs a `release-note` block that names the replacement "
            "and the release that removes the old one."
        ]
    if kind == API_CHANGE:
        return ["`kind/api-change` needs a `release-note` block that explains what broke and how to migrate."]
    reasons = []
    if any(label in c.labels for label in ("touches/config-schema", "touches/report-schema")):
        reasons.append("adds, changes or removes a config or report field")
    if c.changes_pinned_behavior:
        reasons.append("changes a pinned behavior")
    if not reasons:
        return []
    return [f"This PR {' and '.join(reasons)}, so its description needs a `release-note` block that says what changed."]


def check_gates(c: cc.Classification) -> list[str]:
    other = [p for p in c.paths if p not in c.gate_paths]
    if c.gate_paths and other:
        return [f"Gate changes land alone. Gate files: {shown(c.gate_paths)}. Other files: {shown(other)}."]
    return []


def find_problems(pr: PullRequest, c: cc.Classification) -> list[str]:
    pr_kinds = kinds_of(pr.labels)
    kind = pr_kinds[0] if len(pr_kinds) == 1 else ""
    if kind:
        problems = check_kind(kind, c)
    elif pr_kinds:
        problems = [f"Pick one kind or split the PR. Found {', '.join(pr_kinds)}."]
    else:
        ignored = [label for label in pr.labels if label.startswith("kind/") and label not in KINDS]
        if ignored:
            verb = "is" if len(ignored) == 1 else "are"
            problems = [f"No kind. {shown(ignored)} {verb} not counted here. Add one of {', '.join(KINDS)} with `/kind`."]
        else:
            problems = [f"No kind. Add one of {', '.join(KINDS)} with `/kind`."]
    return problems + check_release_note(pr.body, c, kind) + check_gates(c)


def render_comment(problems: list[str], c: cc.Classification, copied: Copied | None = None) -> str:
    report = REPORT_UNSAFE.sub("", cc.report(c))
    if len(report) > REPORT_LIMIT:
        report = report[:REPORT_LIMIT] + "\n(cut short)"
    lines = [COMMENT_MARKER, "PR category check. Report-only for now: nothing here blocks a merge.", ""]
    if copied:
        lines += [
            f"Copied `{copied.kind}` from #{copied.issue}, which this PR fixes. "
            "If the PR is another kind, swap it with `/remove-kind` and `/kind`.",
            "",
        ]
    if problems:
        lines += ["To pass:", *(f"{i}. {problem}" for i, problem in enumerate(problems, 1))]
    else:
        lines.append("All conditions are met.")
    lines += ["", "<details>", "<summary>What the diff does</summary>", "", "```text", report, "```", "", "</details>"]
    return "\n".join(lines)


def load_pr(api: Api, number: int) -> PullRequest:
    data = api.get(f"/pulls/{number}")
    return PullRequest(number, text(data, "body"), label_names(data), text(data, "base", "sha"), text(data, "head", "sha"))


def load_issue(api: Api, number: int) -> Issue | None:
    try:
        data = api.get(f"/issues/{number}")
    except ApiError as e:
        if e.status in (404, 410):
            return None
        raise
    return Issue(number, label_names(data), dig(data, "pull_request") is not None)


def load_changes(api: Api, pr: PullRequest) -> tuple[list[cc.FileChange], list[cc.Commit]]:
    """The pull request's changed files and commits, read through the API."""
    merge_base = text(api.get(f"/compare/{pr.base_sha}...{pr.head_sha}"), "merge_base_commit", "sha")
    tree = api.get(f"/git/trees/{merge_base}?recursive=1")
    if dig(tree, "truncated"):
        raise ApiError(200, f"/git/trees/{merge_base}", "the tree listing was cut short")
    entries = dig(tree, "tree")
    base_blobs = {text(entry, "path"): text(entry, "sha") for entry in (entries if isinstance(entries, list) else [])}

    def side(path: str, ref: str, blob: str) -> bytes:
        # files the classifier parses are fetched. the rest are only compared, so the blob id stands in.
        if cc.needs_content(path):
            return api.raw(f"/contents/{urllib.parse.quote(path)}?ref={ref}")
        return blob.encode()

    files: list[cc.FileChange] = []
    for entry in api.get_all(f"/pulls/{pr.number}/files"):
        path, status = text(entry, "filename"), text(entry, "status")
        deleted = dig(entry, "deletions")
        deletions = deleted if isinstance(deleted, int) else 0
        head = None if status == "removed" else side(path, pr.head_sha, text(entry, "sha"))
        if status == "renamed":
            # split into a removal and an addition, the way the local loader's --no-renames does
            previous = text(entry, "previous_filename")
            files.append(cc.FileChange(previous, side(previous, merge_base, base_blobs.get(previous, "")), None))
            files.append(cc.FileChange(path, None, head))
        elif status in ("added", "copied"):
            files.append(cc.FileChange(path, None, head))
        else:
            files.append(cc.FileChange(path, side(path, merge_base, base_blobs.get(path, "")), head, deletions))

    commits = [
        cc.Commit(
            f"{text(entry, 'commit', 'author', 'name')} ({text(entry, 'author', 'login')})", text(entry, "commit", "message")
        )
        for entry in api.get_all(f"/pulls/{pr.number}/commits")
    ]
    return files, commits


def kind_to_copy(api: Api, repo: str, pr: PullRequest) -> Copied | None:
    """The kind of the one issue this pull request fixes, when the pull request states no kind of its own.

    `Part of #N` never counts: a step toward a feature is often a cleanup or a test.
    """
    if kinds_of(pr.labels) or KIND_COMMAND.search(pr.body):
        return None
    fixed = [link.number for link in find_links(pr.body, repo) if link.closes]
    if len(fixed) != 1:
        return None
    issue = load_issue(api, fixed[0])
    if issue is None or issue.is_pull_request:
        return None
    issue_kinds = kinds_of(issue.labels)
    return Copied(issue_kinds[0], issue.number) if len(issue_kinds) == 1 else None


def decide(api: Api, repo: str, number: int, opened: bool = False) -> Outcome:
    """Read one pull request and work out its labels, problems and comment. Writes nothing.

    `opened` says this run is the pull request being opened, the one time a kind is copied onto it.
    """
    pr = load_pr(api, number)
    classification = cc.classify(*load_changes(api, pr))
    copied = kind_to_copy(api, repo, pr) if opened else None
    if copied:
        # hold the pull request to the kind it is about to get
        pr = replace(pr, labels=(*pr.labels, copied.kind))
    problems = find_problems(pr, classification)
    wanted, current = set(classification.labels), set(pr.labels)
    add = [label for label in cc.LABELS if label in wanted - current]
    return Outcome(
        number=number,
        problems=problems,
        add=[copied.kind, *add] if copied else add,
        remove=[label for label in cc.LABELS if label in current - wanted],
        comment=render_comment(problems, classification, copied),
    )


def apply(api: Api, outcome: Outcome) -> None:
    """Make the pull request's labels and comment match the outcome."""
    issue = f"/issues/{outcome.number}"
    if outcome.add:
        api.send("POST", f"{issue}/labels", {"labels": outcome.add})
    for label in outcome.remove:
        try:
            api.send("DELETE", f"{issue}/labels/{urllib.parse.quote(label, safe='')}")
        except ApiError as e:
            if e.status != 404:  # 404: someone already removed it
                raise
    ours = [
        comment
        for comment in api.get_all(f"{issue}/comments")
        # only ever edit this workflow's own comment. anyone can post the marker.
        if text(comment, "user", "login") == COMMENT_AUTHOR and text(comment, "body").startswith(COMMENT_MARKER)
    ]
    if not ours:
        api.send("POST", f"{issue}/comments", {"body": outcome.comment})
    elif text(ours[0], "body") != outcome.comment:
        api.send("PATCH", f"/issues/comments/{dig(ours[0], 'id')}", {"body": outcome.comment})


def summary(outcome: Outcome) -> str:
    lines = [f"#{outcome.number}: {'conditions not met' if outcome.problems else 'ok'}"]
    lines += [f"  add label {label}" for label in outcome.add]
    lines += [f"  remove label {label}" for label in outcome.remove]
    lines += [f"  problem: {problem}" for problem in outcome.problems]
    return "\n".join(lines)


def load_event(args: argparse.Namespace) -> object:
    event: object = json.loads(Path(args.event).read_text()) if args.event else {}
    return event


def targets(api: Api, args: argparse.Namespace) -> tuple[list[int], bool]:
    """The pull requests to process, and whether their problems fail this run.

    A run started by one pull request fails on that pull request's problems. A
    sweep over every open pull request only refreshes their labels and comments.
    """
    pr = args.pr or dig(load_event(args), "pull_request", "number")
    if isinstance(pr, int):
        return [pr], True
    return [n for p in api.get_all("/pulls?state=open") if isinstance(n := dig(p, "number"), int)], False


def main(argv: list[str] | None = None, api: Api | None = None) -> int:
    parser = argparse.ArgumentParser(description="Label a pull request by what its diff does and check it against its kind.")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"), help="owner/name. Default: $GITHUB_REPOSITORY")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--pr", type=int, help="Check this pull request. Exits 1 when its conditions are not met.")
    target.add_argument("--event", help="Path to a GitHub event payload. Picks the pull request it is about.")
    parser.add_argument("--dry-run", action="store_true", help="Print what would change and write nothing")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Apply labels and comment, but exit 0 when conditions are not met (still exits 2 on API errors)",
    )
    args = parser.parse_args(argv)
    if not args.repo:
        parser.error("--repo or $GITHUB_REPOSITORY is required")
    api = api or GitHubApi(args.repo, os.environ.get("GITHUB_TOKEN"))

    failed = errored = False
    try:
        numbers, fail_on_problems = targets(api, args)
    except ApiError as e:
        print(e, file=sys.stderr)
        return 2
    # a kind is copied once: on the run that a pull request's `opened` event starts, never on a sweep
    opened = fail_on_problems and dig(load_event(args), "action") == "opened"
    for number in numbers:
        try:
            outcome = decide(api, args.repo, number, opened)
            if not args.dry_run:
                apply(api, outcome)
        except ApiError as e:
            print(f"#{number}: {e}", file=sys.stderr)
            errored = True
            continue
        print(summary(outcome))
        failed = failed or (fail_on_problems and not args.report_only and bool(outcome.problems))
    return 2 if errored else int(failed)


if __name__ == "__main__":
    sys.exit(main())
