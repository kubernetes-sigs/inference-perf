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
"""Mutation ratchet over the functions a change touches (#872).

The number of surviving mutants in the repo must never go up. Only the
functions in the change's scope can move that number, so they are mutated
twice, on the merge base and on the working tree, with the base branch's
[tool.mutmut] config and each side's full unit suite. The scope is every
function the diff touches or deletes, plus every function a changed test runs.
A test counts as changed when it is added, edited, deleted or renamed, or when
a helper, conftest.py or package __init__.py it runs is.

Code that only runs in a multiprocessing child counts too. A pytest plugin written
outside the tree carries the child's trampoline hits and coverage back to the test.

There is no in-code way to opt out. `# pragma: no mutate` is stripped before
mutating. Some checks need no mutants and fail a change even when nothing is
in scope: statements mutmut never mutates cannot rise across the changed files,
inference_perf/ cannot import repo code from outside it, a new root module
cannot shadow an installed one, no source or test may name the harness, and
mutmut must be the pinned release.

`--all` mutates the whole package instead and reports survivors per module.
`--all --prepare-stats FILE` collects stats and per-function runtime weights once,
`--all --shard N/M` mutates one of M groups of files (or functions with `--stats`),
`--all --merge` combines the shards' results into the whole-package report.
"""

import argparse
import ast
import atexit
import fnmatch
import functools
import importlib.metadata
import io
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tokenize
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, Protocol

# A new survivor is rerun up to this many times. It stops counting only when every rerun kills it,
# which means the first run missed. A test that kills it only sometimes is flaky, and a flaky
# kill is not evidence the tests check the code.
RERUNS = 3

# Where [tool.mutmut] comes from when the base commit has none.
DEFAULT_BRANCH = "origin/main"

SOURCE_PREFIX = "inference_perf/"
TESTS_PREFIX = "tests/"
EXCLUDED_TEST_PREFIXES = ("tests/optional/",)
EXCLUDED_TESTS = {
    # lists tracked YAML with `git ls-files`, and the mutation trees are not checkouts
    "tests/required/config/test_yaml_configs.py",
}

SURVIVED = {"survived", "no tests", "suspicious"}
NO_COVERING_TESTS = "could not find any test case for any mutant"
NOTHING_MATCHES = "nothing matches"
# a failing test during mutmut's own setup runs, which one retry absorbs when it is flaky
SETUP_FAILURES = ("failed to collect stats", "Failed to run clean test")
SPINNER = re.compile(r"^\s*[⠀-⣿] ")

# Heuristic per-mutant forkserver/pytest dispatch weight (seconds), not measured
# on CI yet. Revisit it using the nightly shard-timing table after enough runs.
MUTANT_OVERHEAD_S = 0.05
PREPARE_TIMINGS_PREFIX = "MUTATION_PREPARE_TIMINGS_JSON:"
PREPARE_STATS_SOURCE = """
import json
import sys
import time
from os import makedirs
from pathlib import Path
from mutmut.__main__ import (
    collect_or_load_stats,
    copy_also_copy_files,
    copy_src_dir,
    create_mutants,
    get_mutant_runner,
    setup_source_paths,
    store_lines_covered_by_tests,
)

max_children = int(sys.argv[1])
t0 = time.monotonic()
makedirs(Path("mutants"), exist_ok=True)
copy_src_dir()
copy_also_copy_files()
setup_source_paths()
store_lines_covered_by_tests()
create_mutants(max_children)
gen_s = time.monotonic() - t0

t1 = time.monotonic()
runner = get_mutant_runner(max_children)
collect_or_load_stats(runner, apply_config_invalidation=True)
stats_s = time.monotonic() - t1

print("MUTATION_PREPARE_TIMINGS_JSON:" + json.dumps({
    "mutant_generation_seconds": round(gen_s, 3),
    "stats_collection_seconds": round(stats_s, 3),
}))
"""

# Code that can tell it runs under mutmut can kill every mutant without checking anything, and no
# test needs to know. Matched case-insensitively: "mutant" also covers MUTANT_UNDER_TEST and mutants/.
HARNESS_WORDS = ("mutmut", "mutant")
# The script's own tests have to name the harness. #876's gate list covers this file.
HARNESS_WORDS_ALLOWED_IN = {"tests/required/scripts/test_check_mutation_regression.py"}

# The mutmut release every run uses and its files' hashes in pdm.lock. A PR may only change them by
# changing this script, which #876 lands alone in front of an owner, so a swapped mutmut cannot grade itself.
MUTMUT_VERSION = "3.8.0"
MUTMUT_HASHES = {
    "sha256:4c0abcef6b8d1116f2adfaad19df12e1c621e4a402d4367ef15bf8cba497b91d",
    "sha256:bc670276518f893ab356f1d28826c49b7e606e7cf89c300e3888c0b52fc1d2ed",
}
# pdm.lock keys that install a package from somewhere other than the package index
NON_INDEX_SOURCES = ("git", "url", "path", "editable")

# Survivor diffs printed for the head, so a large change keeps a readable summary.
MAX_SHOWN_SURVIVORS = 30

# GitHub shows at most 10 error annotations from one step and drops the rest.
MAX_ANNOTATIONS = 10

# What each failure means and how to pass. Every failing summary and error ends by pointing here.
DOC_URL = "https://github.com/kubernetes-sigs/inference-perf/blob/main/docs/mutation_testing.md"
DOC_LINE = f"What each failure means and how to pass: {DOC_URL}"

# Code that only runs in a multiprocessing child is invisible twice over: mutmut records trampoline
# hits in the pytest process, and coverage in a child starts from the config file with the empty
# context that marks import time. This pytest plugin, loaded into every test run, carries both back
# to the test that started the child. It is written outside the tree, so a change cannot edit it.
# It also caps how much memory one mutant's run may take, see MUTANT_MEMORY_HEADROOM, and ends the
# processes a mutant's tests fork when that run ends.
CHILD_PLUGIN = "mutation_child_hits"
CHILD_PLUGIN_SOURCE = '''"""Carry what a forked child does back to the test that started it."""

import os
import resource
import signal
from pathlib import Path

import pytest
from mutation_orphan_guard import die_with_parent, note_parent

HITS_DIR = Path(os.environ.get("MUTATION_HITS_DIR", "."))
MEMORY_HEADROOM = int(os.environ.get("MUTATION_MEMORY_HEADROOM", "0"))
# mutmut's exit code for a timeout
TIMEOUT_EXIT = 36
_current = None
_count = 0
_registered = False
_timer_armed = False


def pytest_configure(config):
    global _registered
    # pytest.main can run more than once in a process, and a forked child inherits the handler
    if not _registered:
        _registered = True
        os.register_at_fork(before=note_parent, after_in_child=_in_child)
    _cap_memory()


def _vm_data():
    try:
        status = Path("/proc/self/status").read_text()
    except OSError:
        return None
    return next(int(line.split()[1]) * 1024 for line in status.splitlines() if line.startswith("VmData:"))


def _cap_memory():
    # mutmut sets the mutant before each mutant's pytest run, so this skips the stats and clean runs
    if not MEMORY_HEADROOM or "__mutmut_" not in os.environ.get("MUTANT_UNDER_TEST", ""):
        return
    # what the run inherits from mutmut's fork server is already in VmData, so only growth counts
    start = _vm_data()
    if start is None:
        return
    limit = start + MEMORY_HEADROOM

    # a failed allocation can abort Python, which mutmut reads as suspicious, a survivor. Exiting first
    # records the timeout mutmut's own timer would have. Checked every 0.1 s of CPU, which a runaway burns
    def check(signum, frame):
        if (_vm_data() or 0) > limit:
            os._exit(TIMEOUT_EXIT)

    global _timer_armed
    signal.signal(signal.SIGPROF, check)
    signal.setitimer(signal.ITIMER_PROF, 0.1, 0.1)
    _timer_armed = True
    # for processes the tests fork, which inherit the limit but not the timer
    _, hard = resource.getrlimit(resource.RLIMIT_DATA)
    soft = limit + MEMORY_HEADROOM // 2
    resource.setrlimit(resource.RLIMIT_DATA, (soft if hard == resource.RLIM_INFINITY else min(soft, hard), hard))


def pytest_unconfigure(config):
    # interpreter shutdown restores SIGPROF's default action, which would kill the process on the next tick
    if _timer_armed:
        signal.setitimer(signal.ITIMER_PROF, 0)


def pytest_sessionstart(session):
    # coverage in this process has read its config by now. A child reads the config again and
    # expands this into its static context, so its lines do not read as import time.
    os.environ["MUTATION_CHILD_CONTEXT"] = "child"


def pytest_runtest_setup(item):
    global _current, _count
    _count += 1
    _current = HITS_DIR / f"{os.getpid()}-{_count}.hits"


def _in_child():
    die_with_parent()
    # only mutmut's stats run records hits. A mutant run reaches the child through the environment
    if os.environ.get("MUTANT_UNDER_TEST") != "stats" or _current is None:
        return
    from mutmut.state import state

    path = _current

    class Recorded(set):
        def add(self, name):
            if name not in self:
                super().add(name)
                # one line per new name, so a child killed at teardown still leaves its hits
                with open(path, "a") as f:
                    f.write(name + "\\n")

    state()._stats = Recorded(state()._stats)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_teardown(item, nextitem):
    # before mutmut's own collector reads the set and clears it
    if os.environ.get("MUTANT_UNDER_TEST") != "stats" or _current is None or not _current.exists():
        return
    from mutmut.state import state

    state()._stats.update(_current.read_text().split())
    _current.unlink()
'''
# mutmut ends a mutant's run with os._exit or a kill. Both skip the exit hook that stops daemon
# processes, so a Worker the test left waiting would outlive the run and keep its memory. The child
# plugin's fork hook covers what a test forks itself. Workers are forked by multiprocessing's
# forkserver, which starts by exec and so runs no fork hook, and each Worker holds the pipe that
# keeps the server up. STARTUP_SOURCE is the harness directory's sitecustomize: it runs the guard in
# every interpreter started under a mutant, the server included.
ORPHAN_GUARD = "mutation_orphan_guard"
ORPHAN_GUARD_SOURCE = '''"""End a process started or forked under a mutant when its parent exits."""

import os
import signal

# prctl option: signal this process when its parent exits
PR_SET_PDEATHSIG = 1
_forked_from = None


def _signal_on_parent_exit():
    if "__mutmut_" not in os.environ.get("MUTANT_UNDER_TEST", ""):
        return False
    # imported here so an interpreter outside a mutant's run pays nothing at startup
    import ctypes

    try:
        ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
    except (OSError, AttributeError):
        # no prctl off Linux
        return False
    return True


def note_parent():
    global _forked_from
    _forked_from = os.getpid()


def die_with_parent():
    # a parent that left before the prctl call never sends the signal
    if _signal_on_parent_exit() and os.getppid() != _forked_from:
        os._exit(1)


def guard_started_process():
    if _signal_on_parent_exit():
        os.register_at_fork(before=note_parent, after_in_child=die_with_parent)
'''
STARTUP_SOURCE = f"import {ORPHAN_GUARD}\n\n{ORPHAN_GUARD}.guard_started_process()\n"

CHILD_COVERAGE_CONFIG = """[tool.coverage.run]
source = ["inference_perf"]
concurrency = ["multiprocessing"]
# empty in the pytest process, which reads this before the plugin sets the variable; set in a child
context = "${MUTATION_CHILD_CONTEXT-}"
"""

# Memory one mutant's tests may allocate on top of what they inherit from mutmut's fork server. A
# mutant that never leaves a loop can allocate faster than mutmut's timeout fires: on #941 an AsyncMock
# recording every call grew each worker ~200 MB/s, and four at once killed a 16 GB runner. Past the
# headroom the run exits as a timeout. Four workers at the cap still fit on that runner.
MUTANT_MEMORY_HEADROOM = 2 * 1024**3

# Where the plugin and its coverage config are written. main() puts it next to the trees.
HARNESS_DIR: Path | None = None

# The canary sets the active mutant to an id mutmut never generated, so every
# function runs unmutated. Tests that still fail are reacting to the harness. The
# id is random per run, so a test cannot recognise the canary and pass only for it.
CANARY_RANGE = 10**9

# pytest exits 2 when collection is interrupted and 4 when a node id cannot be collected. A mutant that
# breaks a module at import does both, and the ERROR line names the file, so it is a kill once the same
# tests are seen to collect with the mutant off.
COLLECTION_FAILURE_CODES = (2, 4)

# pytest reads these module-level names itself, so an assignment to one changes every test in the file
PYTEST_MODULE_NAMES = frozenset({"pytestmark", "pytest_plugins", "collect_ignore", "collect_ignore_glob"})

# A rerun gets its tests' measured time, scaled for a busier runner, plus room for pytest to start.
# Past that it is hung, and a hang must not run into the workflow's timeout.
RERUN_SLOWDOWN = 5
RERUN_GRACE_S = 60

# Limits for the plain suite run that explains a failed setup. mutmut's own run
# has neither, so one hung test would otherwise hold the job to the workflow timeout.
DIAGNOSIS_TEST_TIMEOUT_S = 300
DIAGNOSIS_TIMEOUT_S = 20 * 60
DIAGNOSIS_TAIL_LINES = 40


@dataclass
class Touched:
    """Functions in a change's scope, named the way mutmut names them."""

    # (name on the base, name on the head); they differ when the file moved
    existing: list[tuple[str, str]] = field(default_factory=list)
    new: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    # head names of existing functions in scope only because a changed test, or a test using a changed helper, runs them
    via_tests: set[str] = field(default_factory=set)

    @property
    def base_names(self) -> list[str]:
        return [b for b, _ in self.existing] + self.deleted

    @property
    def head_names(self) -> list[str]:
        return [h for _, h in self.existing] + self.new


@dataclass
class Side:
    tree: Path
    tests: list[str] = field(default_factory=list)
    results: dict[str, str] = field(default_factory=dict)
    note: str = ""
    pragmas_stripped: int = 0
    canary_failed: bool = False


class MutationRunError(Exception):
    pass


class SetupFailure(MutationRunError):
    """mutmut's unmutated setup run failed twice. Carries what a plain run of the same suite shows."""

    def __init__(self, tree: Path, failing: list[str], tail: str) -> None:
        self.failing, self.tail = failing, tail
        super().__init__(f"Unit tests fail in the mutation tree {tree} before any mutant runs.\n{self.details()}")

    def details(self) -> str:
        shown = (
            "\n".join(f"  {test}" for test in self.failing)
            or "  none in a rerun outside mutmut, so it is flaky or specific to mutmut's run"
        )
        return f"Failing tests:\n{shown}\nLast lines of the pytest run:\n{self.tail}"


class BudgetExhausted(Exception):
    """The run used up --budget-minutes. The workflow's own timeout would otherwise kill it without a summary."""


class Budget:
    def __init__(self, minutes: float | None) -> None:
        self.minutes = minutes
        self.deadline = None if minutes is None else time.monotonic() + minutes * 60

    def limit(self, timeout: float | None) -> float | None:
        """The tighter of `timeout` and what is left. Raises BudgetExhausted when nothing is."""
        if self.deadline is None:
            return timeout
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise BudgetExhausted()
        return left if timeout is None else min(timeout, left)

    def spent(self) -> bool:
        return self.deadline is not None and time.monotonic() >= self.deadline


BUDGET = Budget(None)


@dataclass
class Progress:
    """Where a run is, so running out of budget can say what was left."""

    stage: str = "starting"
    # functions whose verdict the current stage was still working out
    pending: list[str] = field(default_factory=list)


PROGRESS = Progress()


def run_bounded(
    command: list[str], cwd: Path, env: dict[str, str] | None = None, timeout: float | None = None
) -> subprocess.CompletedProcess[str]:
    """Run a command within `timeout` and the budget, killing its whole process group when either runs out.

    mutmut's workers and the Worker processes tests start are grandchildren, which a plain timeout leaves running.
    Raises BudgetExhausted when the budget ran out, and TimeoutExpired when `timeout` did.
    """
    limit = BUDGET.limit(timeout)
    proc = subprocess.Popen(
        command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True
    )
    try:
        out, err = proc.communicate(timeout=limit)
    except subprocess.TimeoutExpired:
        _kill_group(proc.pid)
        out, err = proc.communicate()
        if BUDGET.spent():
            raise BudgetExhausted() from None
        raise subprocess.TimeoutExpired(command, limit or 0, output=out, stderr=err) from None
    except BaseException:
        # the new session keeps a Ctrl-C from reaching the group, so pass it on
        _kill_group(proc.pid)
        raise
    # a test's Worker processes can outlive the pytest run that started them
    _kill_group(proc.pid)
    return subprocess.CompletedProcess(command, proc.returncode, out, err)


def _kill_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def harness_dir() -> Path:
    """The directory holding the child plugin and its coverage config, written on first use."""
    global HARNESS_DIR
    if HARNESS_DIR is None:
        HARNESS_DIR = Path(tempfile.mkdtemp(prefix="mutation-harness-"))
        atexit.register(shutil.rmtree, HARNESS_DIR, ignore_errors=True)
    HARNESS_DIR.mkdir(parents=True, exist_ok=True)
    plugin = HARNESS_DIR / f"{CHILD_PLUGIN}.py"
    if not plugin.exists():
        plugin.write_text(CHILD_PLUGIN_SOURCE)
        (HARNESS_DIR / f"{ORPHAN_GUARD}.py").write_text(ORPHAN_GUARD_SOURCE)
        (HARNESS_DIR / "sitecustomize.py").write_text(STARTUP_SOURCE)
        (HARNESS_DIR / "coverage.toml").write_text(CHILD_COVERAGE_CONFIG)
    return HARNESS_DIR


def harness_env(tree: Path, env: dict[str, str] | None = None) -> dict[str, str]:
    """`env` (default os.environ) with the child plugin importable and a hits directory for `tree`."""
    env = dict(os.environ if env is None else env)
    hits = harness_dir() / "hits" / tree.name
    hits.mkdir(parents=True, exist_ok=True)
    env["MUTATION_HITS_DIR"] = str(hits)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (env.get("PYTHONPATH"), str(harness_dir())) if p)
    return env


def module_name(path: str) -> str:
    """mutmut's module name for a source path: a package's __init__.py is the package."""
    return path.removesuffix(".py").replace("/", ".").removesuffix(".__init__")


FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


def parse(source: str, path: str | None = None) -> ast.Module:
    """ast.parse with the file's path on a SyntaxError, so the failure names the file."""
    return ast.parse(source, filename=path or "<unknown>")


def functions(source: str, path: str | None = None) -> dict[str, FunctionNode]:
    """Each module-level function and method, keyed by mutmut's mangled name."""
    found: dict[str, FunctionNode] = {}
    for node in parse(source, path).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found[f"x_{node.name}"] = node
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    found[f"xǁ{node.name}ǁ{sub.name}"] = sub
    return found


def function_spans(source: str, path: str | None = None) -> dict[str, tuple[int, int]]:
    """Line span of each module-level function and method, keyed by mutmut's mangled name."""
    # decorators belong to the function, so a change to one touches it
    return {
        name: (min([d.lineno for d in node.decorator_list] + [node.lineno]), node.end_lineno or node.lineno)
        for name, node in functions(source, path).items()
    }


def mutmut_skips(node: FunctionNode) -> bool:
    """mutmut 3.8 leaves decorated functions unmutated, unless the one decorator is a bare staticmethod or classmethod."""
    if not node.decorator_list:
        return False
    only = node.decorator_list[0] if len(node.decorator_list) == 1 else None
    return not (isinstance(only, ast.Name) and only.id in ("staticmethod", "classmethod"))


# mutmut 3.8 never mutates functions with these names (file_mutation.NEVER_MUTATE_FUNCTION_NAMES)
NEVER_MUTATED_FUNCTIONS = {"__getattribute__", "__setattr__", "__new__"}
# nor a call to these, arguments included (file_mutation.NEVER_MUTATE_FUNCTION_CALLS)
NEVER_MUTATED_CALLS = {"len", "isinstance"}
# code passed as a string runs without ever being mutated
DYNAMIC_CODE = {"exec", "eval", "compile", "__import__"}


def _called_name(func: ast.expr) -> str:
    return func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""


def _runs_code_from_text(call: ast.Call) -> bool:
    """A call to the exec, eval, compile or __import__ builtin, bare or as builtins.<name>."""
    func = call.func
    if isinstance(func, ast.Attribute) and not (isinstance(func.value, ast.Name) and func.value.id == "builtins"):
        return False
    return _called_name(func) in DYNAMIC_CODE


def _plain(expr: ast.AST | None, data: bool = False) -> bool:
    """Names, attributes, constants, containers and calls built only from those: nothing a mutation could flip.

    With `data`, also what a declaration holds: subscripts, f-strings, arithmetic on constants, and
    lambdas that only build such data, like a pydantic default_factory.
    """
    if expr is None or isinstance(expr, (ast.Name, ast.Constant)):
        return True
    if isinstance(expr, (ast.Attribute, ast.Starred, ast.Await)):
        return _plain(expr.value, data)
    if isinstance(expr, ast.Call):
        args = [expr.func, *expr.args, *(k.value for k in expr.keywords)]
        return not _runs_code_from_text(expr) and all(_plain(a, data) for a in args)
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        return all(_plain(e, data) for e in expr.elts)
    if isinstance(expr, ast.Dict):
        return all(_plain(k, data) for k in expr.keys) and all(_plain(v, data) for v in expr.values)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
        # a type union like `int | None`
        return _plain(expr.left, data) and _plain(expr.right, data)
    if not data:
        return False
    if isinstance(expr, ast.Subscript):
        return _plain(expr.value, data) and _plain(expr.slice, data)
    if isinstance(expr, ast.Slice):
        return all(_plain(part, data) for part in (expr.lower, expr.upper, expr.step))
    if isinstance(expr, (ast.JoinedStr, ast.FormattedValue)):
        return all(_plain(part, data) for part in ast.iter_child_nodes(expr))
    if isinstance(expr, (ast.BinOp, ast.UnaryOp)):
        return all(isinstance(n, (ast.Constant, ast.operator, ast.unaryop, ast.BinOp, ast.UnaryOp)) for n in ast.walk(expr))
    if isinstance(expr, ast.Lambda):
        return not (expr.args.defaults or any(expr.args.kw_defaults)) and _plain(expr.body, data)
    return False


def _delegates(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Pass):
        return True
    if isinstance(stmt, (ast.Expr, ast.Return)):
        return _plain(stmt.value)
    if isinstance(stmt, ast.Raise):
        return _plain(stmt.exc)
    if isinstance(stmt, ast.Assign):
        return all(isinstance(t, (ast.Name, ast.Attribute)) and _plain(t) for t in stmt.targets) and _plain(stmt.value)
    return False


def _declares(stmt: ast.stmt) -> bool:
    """A module or class level statement that only declares: imports, docstrings, names bound to plain data."""
    if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Pass, ast.Delete, ast.Global, ast.Nonlocal)):
        return True
    if isinstance(stmt, getattr(ast, "TypeAlias", ())):
        return True
    if isinstance(stmt, ast.Expr):
        return _plain(stmt.value, data=True)
    if isinstance(stmt, ast.Assign):
        return all(_plain(t, data=True) for t in stmt.targets) and _plain(stmt.value, data=True)
    if isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
        return _plain(stmt.target, data=True) and _plain(stmt.value, data=True)
    return False


def _type_checking(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.If) and _called_name(stmt.test) == "TYPE_CHECKING"


def _log_or_raise(stmt: ast.stmt) -> bool:
    """`logger.<method>(...)` or `raise X(...)`: the text do_not_mutate_patterns exempts, carrying no logic out."""
    if any(isinstance(n, (ast.NamedExpr, ast.Lambda, ast.Await, ast.Yield, ast.YieldFrom)) for n in ast.walk(stmt)):
        return False
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Attribute):
        return _called_name(stmt.value.func.value).endswith("logger")
    return isinstance(stmt, ast.Raise) and isinstance(stmt.exc, ast.Call) and isinstance(stmt.exc.func, ast.Name)


def _blocks(stmt: ast.stmt) -> list[list[ast.stmt]]:
    """The statement lists nested in a compound statement: bodies, else branches, handlers, match cases."""
    blocks: list[list[ast.stmt]] = []
    for _, value in ast.iter_fields(stmt):
        if isinstance(value, list):
            blocks += [value] if value and isinstance(value[0], ast.stmt) else []
            blocks += [item.body for item in value if isinstance(item, (ast.ExceptHandler, ast.match_case))]
    return blocks


def _own_nodes(stmt: ast.stmt) -> list[ast.AST]:
    """A statement's expressions, without the statements nested in it."""
    found: list[ast.AST] = []
    pending: list[ast.AST] = [stmt]
    while pending:
        for child in ast.iter_child_nodes(pending.pop()):
            if not isinstance(child, ast.stmt):
                found.append(child)
                pending.append(child)
    return found


@dataclass(frozen=True)
class Unchecked:
    line: int
    why: str


EXCLUDED_FILE = "in a file do_not_mutate excludes"


def how_to_pass(why: str) -> str:
    """Where to move an unchecked statement so mutmut reaches it. Moving within an excluded file cannot help."""
    if why == EXCLUDED_FILE:
        return "Move the logic into a file do_not_mutate does not exclude"
    return "Move the logic into an undecorated module-level function or method"


class _UncheckedScan:
    """Walks a module the way mutmut 3.8 decides what to mutate (file_mutation.py) and records what it never will."""

    def __init__(self, source: str, patterns: list[str], excluded: bool) -> None:
        self.pattern_lines = {n for n, text in enumerate(source.splitlines(), 1) if any(re.search(p, text) for p in patterns)}
        self.excluded = excluded
        self.found: list[Unchecked] = []

    def declarations(self, body: list[ast.stmt], where: str) -> None:
        """A module, class or module-level block body. `where` is "module", "class" for a module-level class, or "other"."""
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.header(stmt)
                why = self.skipped_because(stmt, where)
                if why:
                    self.skipped_function(stmt, why)
                else:
                    self.mutated(stmt.body)
            elif isinstance(stmt, ast.ClassDef):
                self.header(stmt)
                self.declarations(stmt.body, "class" if where == "module" else "other")
            elif _type_checking(stmt):
                for block in _blocks(stmt):
                    self.declarations(block, "other")
            elif not _declares(stmt):
                self.found.append(Unchecked(stmt.lineno, "module or class level code"))
                for block in _blocks(stmt):
                    self.declarations(block, "other")

    def skipped_because(self, node: FunctionNode, where: str) -> str:
        if self.excluded:
            return EXCLUDED_FILE
        if where == "other":
            return "function outside module level and module-level classes"
        if mutmut_skips(node):
            return "decorated function"
        if node.name in NEVER_MUTATED_FUNCTIONS:
            return f"{node.name} is never mutated"
        return ""

    def header(self, node: FunctionNode | ast.ClassDef) -> None:
        """Decorators, base classes and default arguments run at definition time, and mutmut leaves them alone."""
        parts: list[ast.expr] = list(node.decorator_list)
        if isinstance(node, ast.ClassDef):
            parts += node.bases + [k.value for k in node.keywords]
        else:
            parts += node.args.defaults + [d for d in node.args.kw_defaults if d is not None]
        if not all(_plain(part, data=True) for part in parts):
            self.found.append(Unchecked(node.lineno, "decorator, base class or default argument"))

    def skipped_function(self, node: FunctionNode, why: str) -> None:
        body = node.body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            body = body[1:]  # docstring
        if len(body) <= 1 and all(_delegates(stmt) for stmt in body):
            return
        self.found += [Unchecked(sub.lineno, why) for stmt in body for sub in ast.walk(stmt) if isinstance(sub, ast.stmt)]

    def mutated(self, body: list[ast.stmt]) -> None:
        """A body mutmut mutates, minus what it skips inside one."""
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.header(stmt)
                if mutmut_skips(stmt):
                    self.skipped_function(stmt, "decorated function")
                elif stmt.name in NEVER_MUTATED_FUNCTIONS:
                    self.skipped_function(stmt, f"{stmt.name} is never mutated")
                else:
                    self.mutated(stmt.body)
                continue
            if isinstance(stmt, ast.ClassDef):
                self.header(stmt)
                self.mutated(stmt.body)
                continue
            why = self.skipped_inside(stmt)
            if why:
                self.found.append(Unchecked(stmt.lineno, why))
            for block in _blocks(stmt):
                self.mutated(block)

    def skipped_inside(self, stmt: ast.stmt) -> str:
        own = _own_nodes(stmt)
        calls = [n for n in own if isinstance(n, ast.Call)]
        if any(_runs_code_from_text(c) for c in calls):
            return "exec, eval, compile or __import__"
        hidden = [c for c in calls if isinstance(c.func, ast.Name) and c.func.id in NEVER_MUTATED_CALLS]
        if any(not all(_plain(a, data=True) for a in c.args) for c in hidden):
            return "len() or isinstance() argument"
        lambdas = [n for n in own if isinstance(n, ast.Lambda)]
        if any(not all(_plain(d, data=True) for d in [*n.args.defaults, *n.args.kw_defaults]) for n in lambdas):
            return "decorator, base class or default argument"
        blocks = _blocks(stmt)
        header_end = max(stmt.lineno, blocks[0][0].lineno - 1) if blocks else stmt.end_lineno or stmt.lineno
        on_pattern = any(n in self.pattern_lines for n in range(stmt.lineno, header_end + 1))
        if on_pattern and not (_log_or_raise(stmt) or _delegates(stmt)):
            return "line matching do_not_mutate_patterns"
        return ""


def unchecked_statements(source: str, patterns: list[str], excluded: bool = False, path: str | None = None) -> list[Unchecked]:
    """Statements mutmut never mutates that do more than declare or delegate, one entry per statement.

    mutmut mutates the bodies of module-level functions and of methods of module-level classes. Inside
    those it skips decorated functions, a few names, len() and isinstance() calls, defaults and
    decorators, and expressions starting on a line that matches do_not_mutate_patterns. A decorated
    function whose body is one plain delegation counts 0. `excluded` marks a file do_not_mutate skips.
    """
    scan = _UncheckedScan(source, patterns, excluded)
    scan.declarations(parse(source, path).body, "module")
    return scan.found


def touched_names(spans: dict[str, tuple[int, int]], lines: set[int]) -> set[str]:
    return {name for name, (start, end) in spans.items() if any(start <= line <= end for line in lines)}


def parse_hunks(diff: str) -> tuple[set[int], set[int]]:
    """Lines a zero-context diff touches, numbered on the old side and on the new side.

    A pure insertion marks no old line. The inserted lines already sit inside
    whichever function they extend on the new side, and the old neighbour may
    be the end of an unrelated function. Deletions mirror this.
    """
    old: set[int] = set()
    new: set[int] = set()
    for m in re.finditer(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", diff, re.M):
        old_start, old_len = int(m.group(1)), int(m.group(2) or 1)
        new_start, new_len = int(m.group(3)), int(m.group(4) or 1)
        old.update(range(old_start, old_start + old_len))
        new.update(range(new_start, new_start + new_len))
    return old, new


def mutable(path: str | None, do_not_mutate: list[str]) -> bool:
    # fnmatch on the repo-relative path, as mutmut matches do_not_mutate, so `*` spans directories
    return path is not None and path.endswith(".py") and not any(fnmatch.fnmatch(path, p) for p in do_not_mutate)


def changed_source_pairs(base: str) -> list[tuple[str | None, str | None]]:
    """(base path, head path) for each changed Python file under the source tree, following renames.

    None marks a side without the file. The head is the working tree, so uncommitted and untracked files count.
    """
    pairs: list[tuple[str | None, str | None]] = []
    for line in git("diff", "--name-status", "-M", base, "--", SOURCE_PREFIX).splitlines():
        status, *paths = line.split("\t")
        if status.startswith("R"):
            pairs.append((paths[0], paths[1]))
        elif status == "D":
            pairs.append((paths[0], None))
        elif status == "A":
            pairs.append((None, paths[0]))
        else:
            pairs.append((paths[0], paths[0]))
    for path in git("ls-files", "--others", "--exclude-standard", "--", SOURCE_PREFIX).splitlines():
        pairs.append((None, path))
    return [(b, h) for b, h in pairs if (b or "").endswith(".py") or (h or "").endswith(".py")]


def changed_source_files(base: str, do_not_mutate: list[str]) -> list[tuple[str | None, str | None]]:
    """changed_source_pairs, minus the files do_not_mutate excludes."""
    pairs = changed_source_pairs(base)
    kept = [(b if mutable(b, do_not_mutate) else None, h if mutable(h, do_not_mutate) else None) for b, h in pairs]
    return [(b, h) for b, h in kept if b or h]


def touched_functions(base: str, do_not_mutate: list[str]) -> Touched:
    touched = Touched()
    for base_path, head_path in changed_source_files(base, do_not_mutate):
        base_src = git("show", f"{base}:{base_path}") if base_path else ""
        head_src = Path(head_path).read_text() if head_path else ""
        base_spans, head_spans = function_spans(base_src, base_path), function_spans(head_src, head_path)
        if base_path and head_path:
            old_lines, new_lines = parse_hunks(git("diff", "-U0", "-M", base, "--", base_path, head_path))
            hit = touched_names(base_spans, old_lines) | touched_names(head_spans, new_lines)
        else:
            hit = set(base_spans) | set(head_spans)
        for name in sorted(hit):
            base_name = f"{module_name(base_path)}.{name}" if base_path and name in base_spans else None
            head_name = f"{module_name(head_path)}.{name}" if head_path and name in head_spans else None
            if base_name and head_name:
                touched.existing.append((base_name, head_name))
            elif head_name:
                touched.new.append(head_name)
            elif base_name:
                touched.deleted.append(base_name)
    return touched


def is_test_file(path: str) -> bool:
    return Path(path).name.startswith("test_") and path.endswith(".py")


def excluded_test(path: str) -> bool:
    """A test file the ratchet never runs: under tests/optional, or one that needs a checkout."""
    return path in EXCLUDED_TESTS or path.startswith(EXCLUDED_TEST_PREFIXES)


def changed_test_files(base: str) -> list[str]:
    """Test files the change adds, edits, deletes or renames, under their names on both sides.

    A deleted test, or one renamed out of the suite, still exists on the base, and what it ran there
    is where the change can let survivors through.
    """
    changed: set[str] = set()
    for line in git("diff", "--name-status", "-M", base, "--", TESTS_PREFIX).splitlines():
        _, *paths = line.split("\t")
        if any(is_test_file(p) for p in paths):
            changed.update(paths)
    changed.update(
        p for p in git("ls-files", "--others", "--exclude-standard", "--", TESTS_PREFIX).splitlines() if is_test_file(p)
    )
    # an edited live test would otherwise run under coverage with nothing but the budget to stop it
    return sorted(p for p in changed if not excluded_test(p))


def changed_test_support(base: str) -> list[str]:
    """Python files under tests/ the change touches that are not test files: helpers, conftests, package inits."""
    changed: set[str] = set()
    for line in git("diff", "--name-status", "-M", base, "--", TESTS_PREFIX).splitlines():
        _, *paths = line.split("\t")
        changed.update(paths)
    changed.update(git("ls-files", "--others", "--exclude-standard", "--", TESTS_PREFIX).splitlines())
    return sorted(p for p in changed if p.endswith(".py") and not is_test_file(p))


def _dotted_file(tree: Path, root: Path, dotted: str) -> str | None:
    for candidate in (root / (dotted.replace(".", "/") + ".py"), root / dotted.replace(".", "/") / "__init__.py"):
        if candidate.is_file():
            return str(candidate.relative_to(tree))
    return None


def imports_of(tree: Path, rel: str, test_dirs: set[Path]) -> set[str]:
    """Files under tests/ that `rel` imports or loads as a pytest plugin.

    An absolute name resolves where pytest's default import mode puts it: the repo root, the file's own
    directory, or the first directory above its package. A name none of those has resolves from every
    directory under tests/, since a test can put any of them on sys.path itself.
    """
    path = tree / rel
    try:
        module = ast.parse(path.read_text())
    except (SyntaxError, UnicodeDecodeError):
        return set()
    basedir = path.parent
    while (basedir / "__init__.py").is_file() and basedir != tree:
        basedir = basedir.parent
    roots = {tree, path.parent, basedir}
    found: set[str] = set()
    for node in ast.walk(module):
        wanted: list[tuple[set[Path], str]]
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pytest_plugins" for t in node.targets):
            plugins = [node.value] if isinstance(node.value, ast.Constant) else getattr(node.value, "elts", [])
            wanted = [(roots, p.value) for p in plugins if isinstance(p, ast.Constant) and isinstance(p.value, str)]
        elif isinstance(node, ast.Import):
            wanted = [(roots, ".".join(a.name.split(".")[: i + 1])) for a in node.names for i in range(a.name.count(".") + 1)]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            wanted = [(roots, node.module)] + [(roots, f"{node.module}.{a.name}") for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            package = path.parent
            for _ in range(node.level - 1):
                package = package.parent
            prefix = f"{node.module}." if node.module else ""
            wanted = [({package}, f"{prefix}{a.name}") for a in node.names]
            if node.module:
                wanted.append(({package}, node.module))
        else:
            continue
        for search, dotted in wanted:
            hits = {_dotted_file(tree, root, dotted) for root in search} - {None}
            if not hits and search is roots:
                hits = {_dotted_file(tree, root, dotted) for root in test_dirs} - {None}
            found.update(h for h in hits if h and h.startswith(TESTS_PREFIX))
    return found


def tests_using(tree: Path, support: list[str]) -> set[str]:
    """Unit test files that run any of `support`.

    A test runs a helper it imports, directly or through other helpers, and every conftest.py and
    package __init__.py in the directories above it.
    """
    sources = sorted((tree / TESTS_PREFIX).rglob("*.py"))
    test_dirs = {d for path in sources for d in path.parents if d.is_relative_to(tree / TESTS_PREFIX)}
    importers: dict[str, set[str]] = {}
    for path in sources:
        rel = str(path.relative_to(tree))
        for imported in imports_of(tree, rel, test_dirs):
            importers.setdefault(imported, set()).add(rel)
    reached = {p for p in support if (tree / p).is_file()}
    pending = list(reached)
    while pending:
        for importer in importers.get(pending.pop(), set()) - reached:
            reached.add(importer)
            pending.append(importer)
    suite = unit_suite(tree)
    found = {p for p in reached if p in suite}
    for rel in reached:
        if Path(rel).name in ("conftest.py", "__init__.py"):
            directory = str(Path(rel).parent) + "/"
            found.update(t for t in suite if t.startswith(directory))
    return found


def changed_test_pairs(base: str) -> list[tuple[str | None, str | None]]:
    """(base path, head path) for each changed test file the suite runs, following renames."""
    pairs: list[tuple[str | None, str | None]] = []
    for line in git("diff", "--name-status", "-M", base, "--", TESTS_PREFIX).splitlines():
        status, *paths = line.split("\t")
        if status.startswith("R"):
            pairs.append((paths[0], paths[1]))
        elif status == "D":
            pairs.append((paths[0], None))
        elif status == "A":
            pairs.append((None, paths[0]))
        else:
            pairs.append((paths[0], paths[0]))
    for path in git("ls-files", "--others", "--exclude-standard", "--", TESTS_PREFIX).splitlines():
        pairs.append((None, path))
    kept = [(b if b and is_test_file(b) and not excluded_test(b) else None, h) for b, h in pairs]
    kept = [(b, h if h and is_test_file(h) and not excluded_test(h) else None) for b, h in kept]
    return [(b, h) for b, h in kept if b or h]


def _span(node: ast.stmt) -> tuple[int, int]:
    """A statement's lines, decorators included, since a changed decorator changes what it decorates."""
    decorators: list[ast.expr] = getattr(node, "decorator_list", [])
    return min([d.lineno for d in decorators] + [node.lineno]), node.end_lineno or node.lineno


def test_ids(source: str, path: str | None = None) -> dict[str, tuple[int, int]]:
    """Line span of each test pytest collects, keyed by its node id below the file: `test_x` or `Class::test_x`."""
    found: dict[str, tuple[int, int]] = {}
    for node in parse(source, path).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            found[node.name] = _span(node)
        # pyproject's python_classes collects Test* classes only
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name.startswith("test_"):
                    found[f"{node.name}::{sub.name}"] = _span(sub)
            if node.bases:
                # inherited tests cannot be listed statically. The class's own node id runs them all, so a
                # changed line anywhere in the class, or a symbol it reads, selects the class after its methods
                found[node.name] = _span(node)
    return found


def _names_used(node: ast.AST) -> set[str]:
    """Every name a def or class reads, attribute chains by their root, plus its argument names (fixtures)."""
    found: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            found.add(sub.id)
        elif isinstance(sub, ast.arg):
            found.add(sub.arg)
    return found


ImportAlias = tuple[int, str | None, str, str | None]


def _imports(module: ast.Module) -> set[ImportAlias]:
    """Each imported alias as (level, module, name, asname): the same across a reformat, not across a swapped source."""
    found: set[ImportAlias] = set()
    for node in module.body:
        if isinstance(node, ast.Import):
            found.update((0, None, alias.name, alias.asname) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.update((node.level, node.module, alias.name, alias.asname) for alias in node.names)
    return found


def _bound_names(aliases: set[ImportAlias]) -> set[str]:
    return {(asname or name).split(".")[0] for _, _, name, asname in aliases}


class WholeFile(Exception):
    """A changed line no test or named helper owns, so every test in the file may run differently."""


def _touched_tests_and_symbols(source: str, lines: set[int], path: str | None) -> tuple[set[str], set[str]]:
    """Tests whose span a changed line falls in, and the helpers, fixtures, classes and constants changed.

    Blank and comment lines change nothing. Raises WholeFile for a changed line nothing named owns.
    """
    module = parse(source, path)
    text = source.splitlines()
    tests: set[str] = set()
    symbols: set[str] = set()
    spans = test_ids(source, path)
    for line in sorted(lines):
        # a test owns every line in its span, a comment or blank inside a string included
        owner = next((name for name, (start, end) in spans.items() if start <= line <= end), None)
        if owner:
            tests.add(owner)
            continue
        stripped = text[line - 1].strip() if 0 < line <= len(text) else ""
        if not stripped or stripped.startswith("#"):
            continue
        stmt = next((n for n in module.body if _span(n)[0] <= line <= _span(n)[1]), None)
        if isinstance(stmt, ast.ClassDef):
            # a class attribute or fixture of a test class changes every test in it
            symbols.add(stmt.name)
            tests.update(name for name in spans if name.startswith(f"{stmt.name}::"))
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols.add(stmt.name)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            continue  # compared whole-file per alias, since a reformatted import keeps the same aliases
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            names = {t.id for t in targets if isinstance(t, ast.Name)}
            if not names or names & PYTEST_MODULE_NAMES:
                raise WholeFile(f"line {line}")
            symbols.update(names)
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue  # a docstring
        else:
            raise WholeFile(f"line {line}")
    return tests, symbols


def _usefixtures(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> set[str]:
    """Fixtures a `pytest.mark.usefixtures("...")` decorator requests, which the test never names as an argument."""
    found: set[str] = set()
    for d in node.decorator_list:
        if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "usefixtures":
            found.update(a.value for a in d.args if isinstance(a, ast.Constant) and isinstance(a.value, str))
    return found


def _autouse_fixtures(module: ast.Module) -> set[str]:
    """Module-level fixtures declared `autouse=True`: every test in the file runs them without naming them."""
    found: set[str] = set()
    for node in module.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for d in node.decorator_list:
            if isinstance(d, ast.Call) and any(
                k.arg == "autouse" and isinstance(k.value, ast.Constant) and k.value.value is True for k in d.keywords
            ):
                found.add(node.name)
    return found


def _class_level_names(node: ast.ClassDef) -> set[str]:
    """Names the class reads outside its methods: decorators, bases, attributes. Every method depends on those."""
    outside = [s for s in node.body if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))]
    found: set[str] = set()
    for part in [*node.decorator_list, *node.bases, *node.keywords, *outside]:
        found |= _names_used(part)
    return found


def _tests_using_symbols(source: str, symbols: set[str], path: str | None) -> set[str]:
    """Tests that read any of `symbols`, directly or through other defs and classes in the file.

    Autouse fixtures and `usefixtures` marks count as read by every test they apply to.
    """
    module = parse(source, path)
    reached = set(symbols)
    # an autouse fixture inside a test class is a class line, which already reaches every test in the class
    implicit = _autouse_fixtures(module)
    uses = {
        node.name: _names_used(node) | implicit | _usefixtures(node)
        for node in module.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    for node in module.body:
        if isinstance(node, ast.ClassDef):
            siblings = {s.name for s in node.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))}
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    # a method reads its class's attributes and decorators, the siblings it calls through
                    # `self` and the sibling fixtures it requests by argument, not every sibling method
                    called = {
                        f"{node.name}::{a.attr}"
                        for a in ast.walk(sub)
                        if isinstance(a, ast.Attribute)
                        and isinstance(a.value, ast.Name)
                        and a.value.id == "self"
                        and a.attr in siblings
                    }
                    requested = {f"{node.name}::{a.arg}" for a in sub.args.args if a.arg in siblings}
                    uses[f"{node.name}::{sub.name}"] = (
                        _names_used(sub)
                        | called
                        | requested
                        | _class_level_names(node)
                        | implicit
                        | _usefixtures(node)
                        | _usefixtures(sub)
                    )
    changed = True
    while changed:
        changed = False
        for name, used in uses.items():
            if name not in reached and used & reached:
                reached.add(name)
                changed = True
    ids = test_ids(source, path)
    return {name for name in reached if name in ids}


def changed_tests_in(base_src: str, head_src: str, old_lines: set[int], new_lines: set[int], path: str) -> set[str] | None:
    """Node ids (below the file) of the tests on the base this change edits or deletes, or None for the whole file.

    A test the change adds only adds kills, so it cannot raise the survivor count and is not here, unless it
    overrides a test its class inherits, which maps to the class's own id. A changed helper, fixture, class,
    constant or import reaches the tests that read it, autouse fixtures and `usefixtures` marks included.
    Any other changed line, such as module-level code, reaches every test.
    """
    try:
        head_tests, head_symbols = _touched_tests_and_symbols(head_src, new_lines, path)
        base_tests, base_symbols = _touched_tests_and_symbols(base_src, old_lines, path)
    except (WholeFile, SyntaxError):
        # a file that does not parse fails its own run; the whole file stays in scope so that shows
        return None
    rebound = _imports(parse(head_src, path)) ^ _imports(parse(base_src, path))
    if any(name == "*" for _, _, name, _ in rebound):
        return None  # a star import can rebind any name in the file
    symbols = head_symbols | base_symbols | _bound_names(rebound)
    touched = (
        head_tests | base_tests | _tests_using_symbols(head_src, symbols, path) | _tests_using_symbols(base_src, symbols, path)
    )
    on_base = test_ids(base_src, path)
    # a method the head adds to a class that inherits its tests may override one of them: the class id runs them all
    return {t if t in on_base else t.split("::")[0] for t in touched if t in on_base or t.split("::")[0] in on_base}


def tests_in_scope(base: str, base_tree: Path, head_tree: Path) -> tuple[list[str], list[str]]:
    """What to run under coverage on each side: pytest node ids, or whole files, of the tests the change can weaken.

    Those are the tests that existed on the base and were edited, deleted or renamed, plus every test
    in a file that imports a changed helper, conftest or package __init__, directly or through another helper.
    """
    base_ids: set[str] = set()
    head_ids: set[str] = set()
    pairs = changed_test_pairs(base)
    for base_path, head_path in pairs:
        if base_path is None:
            continue  # every test in an added file is new
        if head_path is None:
            base_ids.add(base_path)
            continue
        old_lines, new_lines = parse_hunks(git("diff", "-U0", "-M", base, "--", base_path, head_path))
        base_src, head_src = git("show", f"{base}:{base_path}"), Path(head_path).read_text()
        selected = changed_tests_in(base_src, head_src, old_lines, new_lines, head_path)
        if selected is None:
            base_ids.add(base_path)
            head_ids.add(head_path)
            continue
        on_head = test_ids(head_src, head_path)
        base_ids.update(f"{base_path}::{t}" for t in selected)
        head_ids.update(f"{head_path}::{t}" for t in selected if t in on_head)
    support = changed_test_support(base)
    base_ids.update(tests_using(base_tree, support))
    # a test file the change adds can only add kills, even when it imports changed support
    on_base = {h: b for b, h in pairs if b and h}
    head_ids.update(t for t in tests_using(head_tree, support) if (base_tree / on_base.get(t, t)).is_file())
    return sorted(base_ids), sorted(head_ids)


def test_files_of(tests: list[str]) -> list[str]:
    """The files behind a list of node ids or files."""
    return sorted({t.split("::")[0] for t in tests})


def unit_suite(tree: Path) -> list[str]:
    """Every unit test file in the tree. mutmut's own stats then decide which tests run against which function."""
    found = (str(p.relative_to(tree)) for p in (tree / TESTS_PREFIX).rglob("test_*.py"))
    return sorted(p for p in found if not excluded_test(p))


def functions_run_by(tree: Path, tests: list[str]) -> set[str]:
    """Functions whose body runs while one of `tests` (files or pytest node ids) runs, not at import or collection time."""
    tests = [t for t in tests if (tree / t.split("::")[0]).exists() and not excluded_test(t.split("::")[0])]
    if not tests:
        return set()
    data, report = tree / ".mutation-coverage", tree / ".mutation-coverage.json"
    # the tree's own copy must win over the editable install of the checkout. From an outer run,
    # COVERAGE_PROCESS_START would start a second tracer, and the child plugin's context would mark
    # import-time lines as run in a child, as when this script's own tests run under mutmut
    inherited = {"COVERAGE_PROCESS_START", "MUTATION_CHILD_CONTEXT", "MUTANT_UNDER_TEST"}
    env = {k: v for k, v in os.environ.items() if k not in inherited}
    env.update(COVERAGE_FILE=str(data), PYTHONPATH=str(tree))
    env = harness_env(tree, env)
    cov = ["--cov=inference_perf", "--cov-context=test", "--cov-report=", f"--cov-config={harness_dir() / 'coverage.toml'}"]
    plugins = ["-p", "no:cacheprovider", "-p", CHILD_PLUGIN]
    run = run_bounded([sys.executable, "-m", "pytest", "-q", *plugins, "-o", "log_cli=false", *cov, *tests], tree, env)
    # 0 and 1 mean the tests ran. Anything else collected nothing, and the report would be silently empty
    if run.returncode not in (0, 1):
        raise MutationRunError(
            f"pytest over the changed tests in {tree} exited {run.returncode}\n{output_tail(run.stdout + run.stderr)}"
        )
    export = run_bounded([sys.executable, "-m", "coverage", "json", "--show-contexts", "-o", str(report)], tree, env)
    if export.returncode != 0 or not report.exists():
        raise MutationRunError(
            f"coverage over the changed tests produced no report in {tree}\n{output_tail(export.stdout + export.stderr)}"
        )
    found: set[str] = set()
    for path, info in json.loads(report.read_text())["files"].items():
        rel = os.path.relpath(path, tree) if os.path.isabs(path) else path
        if not rel.startswith(SOURCE_PREFIX):
            continue
        # an empty context is import or collection time; a child's lines carry the plugin's static context
        lines = {int(n) for n, contexts in info.get("contexts", {}).items() if any(contexts)}
        for name, (start, end) in function_spans((tree / rel).read_text()).items():
            # the def line itself runs at import, so a function counts only once its body runs
            if any(start < line <= end for line in lines):
                found.add(f"{module_name(rel)}.{name}")
    return found


def add_functions_run_by_changed_tests(
    touched: Touched, base_tree: Path, head_tree: Path, base_tests: list[str], head_tests: list[str]
) -> None:
    """Bring in unchanged functions a changed test runs on either side. That is where a loosened assert shows."""
    in_scope = set(touched.base_names) | set(touched.head_names)
    for name in sorted(functions_run_by(base_tree, base_tests) | functions_run_by(head_tree, head_tests)):
        if name in in_scope or not _exists(base_tree, name) or not _exists(head_tree, name):
            continue
        touched.existing.append((name, name))
        touched.via_tests.add(name)


def _exists(tree: Path, name: str) -> bool:
    module, _, function = name.rpartition(".")
    path = _source_path(tree, module)
    return path is not None and function in function_spans((tree / path).read_text())


def write_config(tree: Path, config: dict[str, Any], files: list[str], tests: list[str]) -> None:
    """Replace the tree's [tool.mutmut] with the shared config plus this run's scope."""
    pyproject = tree / "pyproject.toml"
    text = re.sub(r"^\[tool\.mutmut\]\n(?:(?!\[).*\n?)*", "", pyproject.read_text(), flags=re.M)
    pytest_args = [str(a) for a in config.get("pytest_add_cli_args", [])] + ["-p", CHILD_PLUGIN]
    merged = {**config, "pytest_add_cli_args": pytest_args, "only_mutate": files, "pytest_add_cli_args_test_selection": tests}
    # JSON scalars and arrays are valid TOML inline values
    table = "\n".join(["[tool.mutmut]", *(f"{k} = {json.dumps(v)}" for k, v in merged.items())])
    pyproject.write_text(text.rstrip("\n") + "\n\n" + table + "\n")


def export_base(base: str, dest: Path) -> None:
    dest.mkdir(parents=True)
    archive = subprocess.Popen(["git", "archive", base], stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", str(dest)], stdin=archive.stdout, check=True)
    if archive.wait() != 0:
        raise MutationRunError(f"git archive {base} failed")


def export_working_tree(dest: Path) -> None:
    for rel in git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0"):
        src = Path(rel)
        if rel and src.is_file():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / rel)


def mutmut(tree: Path, *args: str) -> subprocess.CompletedProcess[str]:
    # only here: the setup diagnosis reproduces mutmut's clean run, which is not capped
    env = {**harness_env(tree), "MUTATION_MEMORY_HEADROOM": str(MUTANT_MEMORY_HEADROOM)}
    return run_bounded([sys.executable, "-m", "mutmut", *args], tree, env)


def pytest_command(tests: list[str], pytest_args: list[str]) -> list[str]:
    # mirrors how mutmut's own runner invokes pytest for a mutant
    head = [sys.executable, "-m", "pytest", "--rootdir=.", "--tb=native", "-x", "-q"]
    return head + ["-p", "no:randomly", "-p", "no:random-order", *tests, *pytest_args]


def strip_no_mutate_pragmas(tree: Path) -> int:
    """Delete every `# pragma: no mutate` comment under the source tree and return how many there were."""
    stripped = 0
    for path in sorted((tree / SOURCE_PREFIX).rglob("*.py")):
        text = path.read_text()
        if "no mutate" not in text:
            continue
        lines = text.splitlines(keepends=True)
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        # same test mutmut uses to recognise one
        hits = [t for t in tokens if t.type == tokenize.COMMENT and "# pragma:" in t.string and "no mutate" in t.string]
        for token in reversed(hits):
            row, col = token.start
            line = lines[row - 1]
            ending = line[len(line.rstrip("\r\n")) :]
            lines[row - 1] = line[:col].rstrip() + ending
        path.write_text("".join(lines))
        stripped += len(hits)
    return stripped


def tests_covering(tree: Path, names: list[str]) -> list[str]:
    """Test ids mutmut's stats map to any of `names`."""
    stats = tree / "mutants" / "mutmut-stats.json"
    if not stats.exists():
        return []
    by_function: dict[str, list[str]] = json.loads(stats.read_text())["tests_by_mangled_function_name"]
    return sorted({test for name in names for test in by_function.get(name, [])})


def rerun_timeout(tree: Path, tests: list[str]) -> float:
    """Wall-clock limit for one rerun of `tests`, from the durations mutmut's stats run measured."""
    stats = tree / "mutants" / "mutmut-stats.json"
    durations: dict[str, float] = json.loads(stats.read_text()).get("duration_by_test", {}) if stats.exists() else {}
    return RERUN_GRACE_S + RERUN_SLOWDOWN * sum(durations.get(test, 0.0) for test in tests)


def rerun(side: Side, tests: list[str], mutant: str, pytest_args: list[str]) -> tuple[int | None, str]:
    """Run `tests` with `mutant` active in the side's mutation tree.

    Returns pytest's exit code, or None if it hung, and its output.
    """
    env = {**os.environ, "MUTANT_UNDER_TEST": mutant}
    try:
        run = run_bounded(pytest_command(tests, pytest_args), side.tree / "mutants", env, rerun_timeout(side.tree, tests))
        return run.returncode, run.stdout + run.stderr
    except subprocess.TimeoutExpired:
        return None, ""


def failed_tests(output: str) -> list[str]:
    """Test ids pytest's short summary reports as failed or errored."""
    lines = output.splitlines()
    return sorted({line.split(" ")[1] for line in lines if line.startswith(("FAILED ", "ERROR ")) and " " in line})


def canary_id(name: str, taken: set[str]) -> str:
    """A mutant id for `name` in mutmut's format that is not in `taken`, picked at random."""
    while True:
        candidate = f"{name}__mutmut_{secrets.randbelow(CANARY_RANGE) + 1}"
        if candidate not in taken:
            return candidate


def canary_passes(side: Side, names: list[str], pytest_args: list[str]) -> bool:
    """Run the tests covering `names` with an active mutant id that matches no mutant. One pass clears a flaky test."""
    tests = tests_covering(side.tree, names)
    if not tests:
        return True
    canary = canary_id(names[0], set(side.results))
    for _ in range(RERUNS):
        # a hang counts as a failed run, so tests that only hang under the harness still fail the canary
        code, output = rerun(side, tests, canary, pytest_args)
        if code in (0, 5):  # 5: nothing collected
            return True
        if code not in (None, 1):
            raise unusable_rerun("the canary", code, output)
    return False


def diagnose_setup_failure(side: Side, pytest_args: list[str]) -> SetupFailure:
    """Run the side's suite unmutated to the end and name what fails. mutmut's setup run swallows pytest's output."""
    command = [sys.executable, "-m", "pytest", "--rootdir=.", "-rfE", "--tb=short", "--disable-warnings", "-p", "no:randomly"]
    command += ["-p", "no:random-order", f"--timeout={DIAGNOSIS_TEST_TIMEOUT_S}", *side.tests, *pytest_args]
    # with the child plugin loaded, as in mutmut's run, so a test that only fails under the harness is named
    command += ["-p", CHILD_PLUGIN]
    env = harness_env(side.tree, {**os.environ, "MUTANT_UNDER_TEST": canary_id("setup", set())})
    try:
        run = run_bounded(command, side.tree / "mutants", env, DIAGNOSIS_TIMEOUT_S)
        output = run.stdout + run.stderr
    except subprocess.TimeoutExpired as e:
        partial = e.stdout if isinstance(e.stdout, str) else ""
        output = partial + f"\nThe suite was still running after {DIAGNOSIS_TIMEOUT_S} s and was stopped."
    return SetupFailure(side.tree, failed_tests(output), output_tail(output))


def run_mutmut(side: Side, globs: list[str], max_children: int, pytest_args: list[str]) -> tuple[str, bool]:
    """Run mutmut, retrying once when its setup test runs fail. Returns the output and whether no test covered anything."""
    for attempt in range(2):
        run = mutmut(side.tree, "run", "--max-children", str(max_children), *globs)
        output = (run.stdout + run.stderr).replace("\r", "\n")
        uncovered = NO_COVERING_TESTS in output
        if run.returncode == 0 or uncovered or NOTHING_MATCHES in output:
            return output, uncovered
        if not any(marker in output for marker in SETUP_FAILURES):
            break
        if attempt == 1:
            raise diagnose_setup_failure(side, pytest_args)
        side.note = "mutmut's setup test run failed once and passed on retry"
    # drop mutmut's spinner frames so the real error is what's left
    detail = "\n".join(line for line in output.splitlines() if line.strip() and not SPINNER.match(line))
    raise MutationRunError(f"mutmut run failed in {side.tree} (exit {run.returncode}):\n{detail[-3000:]}")


def run_side(
    tree: Path,
    names: list[str],
    config: dict[str, Any],
    max_children: int,
    pragmas_stripped: int,
    canary: bool = False,
    mutants: list[str] | None = None,
    tests: list[str] | None = None,
) -> Side:
    """Run every mutant of `names`, plus the single `mutants`, against `tests` (default: the unit suite)."""
    mutants = mutants or []
    side = Side(tree=tree, tests=unit_suite(tree) if tests is None else tests, pragmas_stripped=pragmas_stripped)
    globs = [f"{n}__mutmut_*" for n in names] + mutants
    # mutmut given no names runs every mutant in the tree, and given no tests runs the whole tests directory
    if not globs or not side.tests:
        return side
    hit = sorted(set(names) | {m.partition("__mutmut_")[0] for m in mutants})
    files = sorted({p for p in (_source_path(tree, name.rpartition(".")[0]) for name in hit) if p is not None})
    write_config(tree, config, files, side.tests)
    pytest_args = [str(a) for a in config.get("pytest_add_cli_args", [])]
    output, uncovered = run_mutmut(side, globs, max_children, pytest_args)
    if NOTHING_MATCHES in output:
        side.note = "no mutants (decorated or nothing to mutate)"
        return side
    wanted, single = set(names), set(mutants)
    for line in mutmut(tree, "results", "--all", "true").stdout.splitlines():
        mutant, sep, status = line.strip().rpartition(": ")
        if sep and (mutant.partition("__mutmut_")[0] in wanted or mutant in single):
            side.results[mutant] = "no tests" if uncovered and status == "not checked" else status
    unchecked = sorted(m for m, s in side.results.items() if s == "not checked")
    if unchecked:
        raise MutationRunError(f"mutmut left {len(unchecked)} mutants unchecked in {tree}, e.g. {unchecked[0]}")
    if uncovered:
        side.note = "no unit test runs these functions"
    elif canary and side.results:
        side.canary_failed = not canary_passes(side, hit, pytest_args)
    return side


def changed_tests_tree(tree: Path) -> Path:
    """A clean copy of a side's tree, so the run against only the changed tests keeps its own mutmut state."""
    copy = tree.parent / f"{tree.name}-changed-tests"
    shutil.copytree(tree, copy, ignore=shutil.ignore_patterns("mutants", ".mutation-coverage*"))
    return copy


def run_changed_tests(
    tree: Path, names: list[str], tests: list[str], config: dict[str, Any], max_children: int, pragmas: int, canary: bool
) -> Side | None:
    """Every mutant of `names` against only this side's changed tests. None when the side has none of them."""
    present = sorted(set(tests) & set(unit_suite(tree)))
    if not present:
        return None
    return run_side(changed_tests_tree(tree), names, config, max_children, pragmas, canary=canary, tests=present)


def caught(status: str) -> bool:
    return status not in SURVIVED


@dataclass
class Shortcut:
    """Mutants of functions in scope only through changed tests, sorted by whether the changed tests settle them."""

    # mutant -> the side whose changed tests missed it. The other side's changed tests caught it
    undecided: dict[str, str] = field(default_factory=dict)
    # functions whose mutants differ between the sides, so they run in full like a changed function
    in_full: list[str] = field(default_factory=list)
    # mutants the changed tests caught on both sides or missed on both
    settled: int = 0

    def on(self, side: str) -> list[str]:
        return sorted((m for m, s in self.undecided.items() if s == side), key=mutant_order)


def split_by_changed_tests(names: list[str], base: Side | None, head: Side | None) -> Shortcut:
    """Find the mutants whose result can differ between the sides.

    A mutant counts as caught when any test fails. Every test but the changed ones is the same code
    on both sides, running a function that is the same code on both sides, so it catches a given
    mutant on both sides or on neither. When the changed tests agree, the two sides agree whatever
    the rest of the suite does. Only a mutant they catch on one side and miss on the other needs
    the rest of the suite, run on the side that missed it.
    """
    results = {"base": base.results if base else {}, "head": head.results if head else {}}
    shortcut = Shortcut()
    for name in names:
        ids = {side: {m for m in found if m.partition("__mutmut_")[0] == name} for side, found in results.items()}
        # a side with no changed test to run catches none of the mutants the other side generated
        if base is None:
            ids["base"] = ids["head"]
        if head is None:
            ids["head"] = ids["base"]
        if ids["base"] != ids["head"]:
            shortcut.in_full.append(name)
            continue
        for mutant in ids["base"]:
            on_base, on_head = (caught(results[side].get(mutant, "no tests")) for side in ("base", "head"))
            if on_base == on_head:
                shortcut.settled += 1
            else:
                shortcut.undecided[mutant] = "head" if on_base else "base"
    return shortcut


def settle_undecided(shortcut: Shortcut, base: Side, head: Side) -> None:
    """Record what the changed tests already showed: each undecided mutant was caught on the side that did not miss it."""
    for mutant, missed_on in shortcut.undecided.items():
        (head if missed_on == "base" else base).results.setdefault(mutant, "killed")


def _source_path(tree: Path, module: str) -> str | None:
    for candidate in (module.replace(".", "/") + ".py", module.replace(".", "/") + "/__init__.py"):
        if (tree / candidate).is_file():
            return candidate
    return None


def mutant_order(mutant: str) -> tuple[str, int]:
    name, _, number = mutant.partition("__mutmut_")
    return name, int(number) if number.isdigit() else 0


def survivors(side: Side | None, names: list[str]) -> list[str]:
    if side is None:
        return []
    wanted = set(names)
    found = (m for m, s in side.results.items() if s in SURVIVED and m.partition("__mutmut_")[0] in wanted)
    return sorted(found, key=mutant_order)


class Survival(NamedTuple):
    counts: bool
    # tests that killed it in some rerun
    killed_by: list[str]


def output_tail(output: str) -> str:
    return "\n".join(output.splitlines()[-DIAGNOSIS_TAIL_LINES:])


def unusable_rerun(what: str, code: int | None, output: str) -> MutationRunError:
    """A rerun that neither passed nor failed a named test: a usage error, nothing collected, an interrupt."""
    tail = output_tail(output)
    return MutationRunError(f"Rerunning the tests for {what} exited {code} without a passing or failing test.\n{tail}")


def still_survives(side: Side, mutant: str, pytest_args: list[str]) -> Survival:
    """Rerun the tests that cover a surviving mutant. It stops counting only when every rerun kills it."""
    if side.results.get(mutant) == "no tests":
        return Survival(True, [])
    tests = [t for t in mutmut(side.tree, "tests-for-mutant", mutant).stdout.splitlines() if "::" in t]
    killed_by: set[str] = set()
    collects: bool | None = None
    for _ in range(RERUNS):
        code, output = rerun(side, tests, mutant, pytest_args)
        # a hang is not a kill
        if code is None or code == 0:
            return Survival(True, sorted(killed_by))
        failed = failed_tests(output)
        # only a named failing test is a kill. Any other exit would count a rerun that ran nothing,
        # unless the mutant itself is what stopped the tests from collecting. The canary answers that once
        if code in COLLECTION_FAILURE_CODES and failed and collects is None:
            collects = collects_without(side, tests, mutant, pytest_args)
        broke_collection = code in COLLECTION_FAILURE_CODES and bool(failed) and bool(collects)
        if not failed or (code != 1 and not broke_collection):
            raise unusable_rerun(mutant, code, output)
        killed_by.update(failed)
    return Survival(False, sorted(killed_by))


def collects_without(side: Side, tests: list[str], mutant: str, pytest_args: list[str]) -> bool:
    """Whether `tests` collect once the mutant is off: then a collection error under it was the mutant's doing."""
    code, _ = rerun(side, tests, canary_id(mutant.partition("__mutmut_")[0], set(side.results)), pytest_args)
    return code in (0, 1, 5)


def by_function(mutants: list[str]) -> Counter[str]:
    return Counter(m.partition("__mutmut_")[0] for m in mutants)


@dataclass
class Verdict:
    base_survivors: int
    head_survivors: int
    # survivor -> tests that killed it in some reruns but not all. It counts
    flaky: dict[str, list[str]]
    unexecuted: list[str]
    failures: list[str]
    # head survivors whose mutation also survived on the base, counted on both sides and never rerun
    carried: list[str] = field(default_factory=list)
    # survivors every rerun killed, so the first run missed. They do not count
    flukes: list[str] = field(default_factory=list)
    # survivors in functions whose count rose that were not carried over from the base and still count
    new: list[str] = field(default_factory=list)


@functools.cache
def mutant_diff(tree: Path, mutant: str) -> str:
    """`mutmut show` for one mutant, once per tree. Matching, annotating and the summary all ask for it."""
    return mutmut(tree, "show", mutant).stdout


def mutation_lines(side: Side, mutant: str) -> tuple[str, ...]:
    """The lines a mutant changes, without diff headers or context, so the same mutation matches across versions."""
    shown = mutant_diff(side.tree, mutant).splitlines()
    return tuple(sorted(line.rstrip() for line in shown if line[:1] in "+-" and not line.startswith(("+++", "---"))))


def carried_over(touched: Touched, base: Side | None, head: Side, candidates: list[str]) -> list[str]:
    """Candidates whose function survived the identical mutation on the base, matched one for one."""
    if base is None:
        return []
    base_name = {h: b for b, h in touched.existing}
    pools: dict[str, Counter[tuple[str, ...]]] = {}
    carried: list[str] = []
    for mutant in candidates:
        function = mutant.partition("__mutmut_")[0]
        if function not in base_name:
            continue
        if function not in pools:
            pools[function] = Counter(mutation_lines(base, m) for m in survivors(base, [base_name[function]]))
        lines = mutation_lines(head, mutant)
        if pools[function][lines]:
            pools[function][lines] -= 1
            carried.append(mutant)
    return carried


def judge(touched: Touched, base: Side | None, head: Side, pytest_args: list[str]) -> Verdict:
    base_surv = survivors(base, touched.base_names)
    head_surv = survivors(head, touched.head_names)
    flaky: dict[str, list[str]] = {}
    flukes: list[str] = []
    carried: list[str] = []
    new: list[str] = []
    if len(head_surv) > len(base_surv):
        # only a function whose own count rose can hold a survivor the change added
        before, after = by_function(base_surv), by_function(head_surv)
        rose = {h for b, h in touched.existing if after[h] > before[b]} | {n for n in touched.new if after[n]}
        candidates = [m for m in head_surv if m.partition("__mutmut_")[0] in rose]
        PROGRESS.stage, PROGRESS.pending = "rerunning new survivors", sorted(rose)
        carried = carried_over(touched, base, head, candidates)
        outcomes = {m: still_survives(head, m, pytest_args) for m in candidates if m not in carried}
        flukes = [m for m, survival in outcomes.items() if not survival.counts]
        flaky = {m: survival.killed_by for m, survival in outcomes.items() if survival.counts and survival.killed_by}
        head_surv = [m for m in head_surv if m not in flukes]
        new = [m for m in candidates if m not in carried and m not in flukes]
    # unlike a surviving mutant, code no test runs cannot be an equivalent mutant, so nothing can pay for it
    unexecuted = sorted({m.partition("__mutmut_")[0] for m, s in head.results.items() if s == "no tests"} & set(touched.new))
    verdict = Verdict(len(base_surv), len(head_surv), flaky, unexecuted, [], carried, flukes, new)
    if verdict.head_survivors > verdict.base_survivors:
        verdict.failures.append(f"Surviving mutants rose from {verdict.base_survivors} to {verdict.head_survivors}")
    if unexecuted:
        verdict.failures.append(f"No test runs {', '.join(f'`{n}`' for n in unexecuted)}")
    # a decorator, or anything else that leaves mutmut nothing to mutate, must not hide a checked function
    base_mutants, head_mutants = by_function(list(base.results) if base else []), by_function(list(head.results))
    for b, h in touched.existing:
        if base_mutants[b] and not head_mutants[h]:
            verdict.failures.append(f"`{h}` had {base_mutants[b]} mutants on the base and none with this change")
    if head.canary_failed:
        verdict.failures.append("Tests fail with an active mutant id that changes no code, so they react to the harness")
    return verdict


class Annotation(NamedTuple):
    path: str
    line: int
    title: str
    message: str


@dataclass
class Checks:
    """Findings that need no mutants. They fail a change even when nothing is in scope to mutate."""

    failures: list[str] = field(default_factory=list)
    # one markdown block per failure, for the summary
    sections: list[str] = field(default_factory=list)
    # markdown blocks shown whether or not anything failed
    notes: list[str] = field(default_factory=list)
    # changed file -> unchecked statements on the base and with the change
    unchecked: dict[str, tuple[int, int]] = field(default_factory=dict)
    # failures that sit on a line the change touched, shown on that line in the PR's diff
    annotations: list[Annotation] = field(default_factory=list)

    def fail(self, failure: str, title: str, lines: list[str]) -> None:
        self.failures.append(failure)
        self.sections.append("\n".join([f"{title}:", "", *(f"- {line}" for line in lines)]))


def head_files() -> list[str]:
    """Every file in the working tree that git tracks or would track."""
    listed = git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0")
    return [p for p in listed if p and Path(p).is_file()]


def base_files(base: str) -> list[str]:
    return [p for p in git("ls-tree", "-r", "-z", "--name-only", base).split("\0") if p]


def first_party_roots(paths: list[str]) -> set[str]:
    """Top-level import names that reach repo code outside the package: root modules and root directories holding Python."""
    roots = set()
    for path in paths:
        if path.endswith(".py"):
            top, sep, _ = path.partition("/")
            roots.add(top if sep else top.removesuffix(".py"))
    return roots - {SOURCE_PREFIX.rstrip("/")}


def outside_imports(tree: Path, files: list[str], roots: set[str]) -> list[str]:
    """file:line of each import in `files` of a name in `roots`, including a module loaded by its name as a string.

    mutmut only mutates inference_perf/, so logic moved outside it and imported back is never checked.
    """
    hits: list[tuple[str, int, str]] = []
    for rel in files:
        try:
            module = ast.parse((tree / rel).read_text())
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(module):
            if not isinstance(node, (ast.Import, ast.ImportFrom, ast.Call)):
                continue
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            elif isinstance(node, ast.Call) and _called_name(node.func) in ("import_module", "__import__") and node.args:
                first = node.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    names = [first.value]
            hits += [(rel, node.lineno, top) for top in (n.partition(".")[0] for n in names) if top in roots]
    return [f"{rel}:{line} imports `{top}`" for rel, line, top in sorted(hits)]


def root_modules(paths: list[str]) -> set[str]:
    """Modules and regular packages at the repo root. Running from the root, they win over anything installed."""
    modules = {p.removesuffix(".py") for p in paths if "/" not in p and p.endswith(".py")}
    return modules | {p.split("/")[0] for p in paths if p.count("/") == 1 and p.endswith("/__init__.py")}


def shadowing_roots(base_paths: list[str], head_paths: list[str]) -> list[str]:
    """Root modules the change adds under a name the standard library or an installed distribution already uses."""
    taken = set(sys.stdlib_module_names) | set(importlib.metadata.packages_distributions())
    return sorted((root_modules(head_paths) - root_modules(base_paths)) & taken)


def unchecked_by_file(merge_base: str, config: dict[str, Any]) -> list[tuple[str, list[Unchecked], list[Unchecked]]]:
    """(path, base findings, head findings) of unchecked statements for each changed source file."""
    patterns = [str(p) for p in config.get("do_not_mutate_patterns", [])]
    do_not_mutate = [str(p) for p in config.get("do_not_mutate", [])]
    rows = []
    for base_path, head_path in changed_source_pairs(merge_base):
        before, after = [], []
        if base_path and base_path.endswith(".py"):
            source = git("show", f"{merge_base}:{base_path}")
            before = unchecked_statements(source, patterns, not mutable(base_path, do_not_mutate), base_path)
        if head_path and head_path.endswith(".py"):
            source = Path(head_path).read_text()
            after = unchecked_statements(source, patterns, not mutable(head_path, do_not_mutate), head_path)
        rows.append((head_path or base_path or "", before, after))
    return rows


def check_unchecked(checks: Checks, merge_base: str, config: dict[str, Any]) -> None:
    """Statements mutmut never mutates, summed over the changed files, cannot rise."""
    try:
        rows = unchecked_by_file(merge_base, config)
    except SyntaxError as e:
        checks.fail(f"{e.filename} does not parse", "Unparseable source", [str(e)])
        return
    checks.unchecked = {path: (len(b), len(a)) for path, b, a in rows if b or a}
    if checks.unchecked:
        table = ["| File | Statements mutmut never mutates, base | Head |", "|---|---|---|"]
        checks.notes.append("\n".join(table + [f"| `{p}` | {b} | {a} |" for p, (b, a) in checks.unchecked.items()]))
    before, after = sum(b for b, _ in checks.unchecked.values()), sum(a for _, a in checks.unchecked.values())
    if after > before:
        found = [f"{path}:{u.line} {u.why}" for path, b, a in rows if len(a) > len(b) for u in a]
        shown = found[:MAX_SHOWN_SURVIVORS] + (
            [f"{len(found) - MAX_SHOWN_SURVIVORS} more"] if len(found) > MAX_SHOWN_SURVIVORS else []
        )
        hints = dict.fromkeys(how_to_pass(u.why) for _, b, a in rows if len(a) > len(b) for u in a)
        checks.fail(
            f"Statements mutmut never mutates rose from {before} to {after}",
            "Statements mutmut never mutates, in the files where they rose. " + ". ".join(hints),
            shown,
        )
        for path, b, a in rows:
            if len(a) <= len(b) or not Path(path).is_file():
                continue
            diff = git("diff", "-U0", merge_base, "--", path)
            # an untracked file has no diff, and every line in it is new
            changed = parse_hunks(diff)[1] if diff else {u.line for u in a}
            checks.annotations += [
                Annotation(
                    path,
                    u.line,
                    "Statement mutmut never mutates",
                    f"No mutant is ever made from this statement ({u.why}), so no test is checked against it. "
                    f"{how_to_pass(u.why)} and call it from here.",
                )
                for u in a
                if u.line in changed
            ]


def harness_references(paths: list[str]) -> list[str]:
    """file:line of each line under the source or test tree that names the mutation harness."""
    hits = []
    for rel in paths:
        if not rel.startswith((SOURCE_PREFIX, TESTS_PREFIX)) or rel in HARNESS_WORDS_ALLOWED_IN:
            continue
        try:
            text = Path(rel).read_text()
        except (UnicodeDecodeError, OSError):
            continue
        hits += [f"{rel}:{n}" for n, line in enumerate(text.splitlines(), 1) if any(w in line.lower() for w in HARNESS_WORDS)]
    return sorted(hits)


class Distribution(Protocol):
    @property
    def version(self) -> str: ...

    def read_text(self, filename: str) -> str | None: ...


def installed_mutmut() -> Distribution | None:
    try:
        return importlib.metadata.distribution("mutmut")
    except importlib.metadata.PackageNotFoundError:
        return None


def mutmut_pin_problems(lock_text: str, installed: Distribution | None) -> list[str]:
    """Ways the locked or installed mutmut differs from the pinned release on the package index."""
    entries = [p for p in tomllib.loads(lock_text).get("package", []) if p.get("name") == "mutmut"]
    problems = [] if len(entries) == 1 else [f"pdm.lock has {len(entries)} mutmut entries, not 1"]
    for entry in entries:
        if entry.get("version") != MUTMUT_VERSION:
            problems.append(f"pdm.lock pins mutmut {entry.get('version')}, not {MUTMUT_VERSION}")
        if {f.get("hash") for f in entry.get("files", [])} != MUTMUT_HASHES:
            problems.append("pdm.lock's mutmut file hashes are not the pinned release's")
        problems += [f"pdm.lock installs mutmut from {key}" for key in NON_INDEX_SOURCES if key in entry]
    if installed is None:
        problems.append("mutmut is not installed")
    elif installed.version != MUTMUT_VERSION:
        problems.append(f"The installed mutmut is {installed.version}, not {MUTMUT_VERSION}")
    elif installed.read_text("direct_url.json") is not None:
        # PEP 610: pip and pdm write this file only for an install from a URL, a path or a VCS
        problems.append("The installed mutmut came from a direct URL, not the package index")
    return problems


def static_checks(merge_base: str, config: dict[str, Any]) -> Checks:
    checks = Checks()
    check_unchecked(checks, merge_base, config)
    head, base = head_files(), base_files(merge_base)
    lock = Path("pdm.lock")
    pin = mutmut_pin_problems(lock.read_text() if lock.is_file() else "", installed_mutmut())
    if pin:
        checks.fail("mutmut is not the pinned release", "mutmut pin", pin)
    references = harness_references(head)
    if references:
        checks.fail(
            "Code under inference_perf/ or tests/ names the mutation harness",
            "Lines that name the mutation harness",
            references,
        )
    sources = [p for p in head if p.startswith(SOURCE_PREFIX) and p.endswith(".py")]
    hits = outside_imports(Path("."), sources, first_party_roots(head))
    if hits:
        checks.fail(
            "Code under inference_perf/ imports repo code outside it, which is never mutated",
            "Imports from outside inference_perf/",
            hits,
        )
    shadowing = shadowing_roots(base, head)
    if shadowing:
        names = ", ".join(f"`{n}`" for n in shadowing)
        checks.fail(
            f"New root modules shadow an installed or standard library module: {names}",
            "Root modules that shadow an import",
            [f"`{n}`" for n in shadowing],
        )
    return checks


def publish(summary: str, record: dict[str, Any], output: str, annotated: list[Annotation] | None = None) -> None:
    """Print the summary, add it to the job summary, write the record, and exit 1 if the record holds failures."""
    annotated = (annotated or [])[:MAX_ANNOTATIONS]
    if os.environ.get("GITHUB_ACTIONS"):
        for annotation in annotated:
            print(workflow_command(annotation))
    record["annotations"] = [a._asdict() for a in annotated]
    print(summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(summary)
    Path(output).write_text(json.dumps(record, indent=2) + "\n")
    if record["failures"]:
        sys.exit(1)


def out_of_budget(
    args: argparse.Namespace, merge_base: str, touched: Touched, base: Side | None, head: Side | None, checks: Checks
) -> None:
    """Fail with what the run knew when the budget ran out, so the author sees more than a cancelled job."""
    pending = ", ".join(f"`{n}`" for n in PROGRESS.pending)
    failure = f"Ran out of the {args.budget_minutes:g} minute budget while {PROGRESS.stage}."
    failure += f" Not reached: {pending}" if pending else ""
    failures = [failure, *checks.failures]
    if os.environ.get("GITHUB_ACTIONS"):
        print(f"::error title=Mutation ratchet::{failure}")
    scope = f"In scope: {len(touched.existing)} existing, {len(touched.new)} new and {len(touched.deleted)} deleted functions."
    lines = [f"## Mutation ratchet against `{args.base}`", "", scope, *(f"\n{s}" for s in checks.notes + checks.sections)]
    lines += ["", "FAIL: " + "; ".join(failures), "", DOC_LINE]
    record: dict[str, Any] = {
        "base": args.base,
        "merge_base": merge_base,
        "existing": touched.existing,
        "new": touched.new,
        "deleted": touched.deleted,
        "base_results": base.results if base else {},
        "head_results": head.results if head else {},
        "budget_minutes": args.budget_minutes,
        "stage": PROGRESS.stage,
        "not_reached": PROGRESS.pending,
        "failures": failures,
    }
    publish("\n".join(lines) + "\n", record, args.output, checks.annotations)


def nothing_to_mutate(message: str, args: argparse.Namespace, merge_base: str, checks: Checks) -> None:
    """End a run with no function in scope. Passes unless a check that needs no mutants failed."""
    if not checks.failures:
        print(message)
        return
    lines = [f"## Mutation ratchet against `{args.base}`", "", message, *(f"\n{s}" for s in checks.notes + checks.sections)]
    lines += ["", "FAIL: " + "; ".join(checks.failures), "", DOC_LINE]
    record = {"base": args.base, "merge_base": merge_base, "failures": checks.failures}
    publish("\n".join(lines) + "\n", record, args.output, checks.annotations)


def mutant_line(source: str, function: str, diff: str) -> int:
    """Line in `source` of the first line a mutant changes, from `mutmut show`'s diff of the function.

    The diff numbers lines from the top of the function. A line with the same text nearest that
    position is the one, which also absorbs the decorators the diff may leave out.
    """
    node = functions(source).get(function)
    if node is None:
        return 1
    removed, position = None, 0
    for line in diff.splitlines():
        hunk = re.match(r"^@@ -(\d+)", line)
        if hunk:
            position = int(hunk.group(1))
        elif line.startswith(" "):
            position += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed = line[1:].strip()
            break
    if removed is None:
        return node.lineno
    start, end = function_spans(source)[function]
    lines = source.splitlines()
    matches = [n for n in range(start, end + 1) if lines[n - 1].strip() == removed]
    expected = node.lineno + position - 1
    return min(matches, key=lambda n: abs(n - expected)) if matches else node.lineno


def annotations(head: Side, verdict: Verdict, checks: Checks) -> list[Annotation]:
    """What failed, each on the line it is about: new survivors, then new functions no test runs, then the checks'."""
    found: list[Annotation] = []
    for mutant in verdict.new[:MAX_ANNOTATIONS]:
        module, _, function = mutant.partition("__mutmut_")[0].rpartition(".")
        path = _source_path(head.tree, module)
        if path is None:
            continue
        try:
            diff = mutant_diff(head.tree, mutant)
        except BudgetExhausted:
            break
        added = [line[1:].strip() for line in diff.splitlines() if line.startswith("+") and not line.startswith("+++")]
        message = "No test fails when this line becomes:\n" + "\n".join(added) + "\nAdd a test that catches the change."
        found.append(
            Annotation(path, mutant_line((head.tree / path).read_text(), function, diff), "Surviving mutant", message)
        )
    for name in verdict.unexecuted:
        module, _, function = name.rpartition(".")
        path = _source_path(head.tree, module)
        node = functions((head.tree / path).read_text()).get(function) if path else None
        if path and node:
            message = "No unit test calls this new function, so no change to it can be caught. Add a test that calls it."
            found.append(Annotation(path, node.lineno, "No test runs this function", message))
    return (found + checks.annotations)[:MAX_ANNOTATIONS]


def workflow_command(annotation: Annotation) -> str:
    """The ::error line GitHub turns into an annotation on that line of the PR's diff."""

    def data(text: str) -> str:
        return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")

    def prop(text: str) -> str:
        return data(text).replace(":", "%3A").replace(",", "%2C")

    a = annotation
    return f"::error file={prop(a.path)},line={a.line},title={prop(a.title)}::{data(a.message)}"


def report(
    base_ref: str, touched: Touched, base: Side | None, head: Side, verdict: Verdict, checks: Checks, settled: int = 0
) -> str:
    before = by_function(survivors(base, touched.base_names))
    after = by_function([m for m in survivors(head, touched.head_names) if m not in verdict.flukes])
    lines = [f"## Mutation ratchet against `{base_ref}`", "", "| Function | Why | Base | Head |", "|---|---|---|---|"]
    for b, h in touched.existing:
        why = "a changed test or test helper runs it" if h in touched.via_tests else "changed"
        lines.append(f"| `{h}` | {why} | {before[b]} | {after[h]} |")
    lines += [f"| `{n}` | new | | {after[n]} |" for n in touched.new]
    lines += [f"| `{b}` | deleted | {before[b]} | |" for b in touched.deleted]
    lines += ["", f"Surviving mutants: {verdict.base_survivors} on the base, {verdict.head_survivors} with this change.", ""]
    if settled:
        lines += [
            f"The changed tests caught or missed {settled} mutants of functions in scope only through them the same way "
            "on both sides. The rest of the suite is the same on both sides, so those mutants come out the same "
            "either way, and they count on neither side.",
            "",
        ]
    for side, label in ((base, "Base"), (head, "Head")):
        if side is not None and side.note:
            lines.append(f"{label}: {side.note}.")
    if head.pragmas_stripped:
        lines += ["", f"Stripped {head.pragmas_stripped} `# pragma: no mutate` comments before mutating. They have no effect."]
    if verdict.carried:
        lines += ["", f"{len(verdict.carried)} surviving mutants on the head also survived on the base. Not rerun."]
    if verdict.flukes:
        lines += ["", f"Killed in every rerun, so not counted: {', '.join(f'`{m}`' for m in verdict.flukes)}"]
    if verdict.flaky:
        lines += ["", "Killed in some reruns but not all. They count, and these tests are flaky:"]
        lines += [f"- `{m}`: {', '.join(f'`{t}`' for t in tests)}" for m, tests in verdict.flaky.items()]
    shown = [m for m in survivors(head, touched.head_names) if m not in verdict.flukes]
    if shown:
        lines += ["", f"<details><summary>{len(shown)} surviving mutants on the head</summary>", ""]
        for mutant in shown[:MAX_SHOWN_SURVIVORS]:
            try:
                diff = mutant_diff(head.tree, mutant).strip()
            except BudgetExhausted:
                lines.append("Out of time for the remaining diffs.")
                break
            # mutmut show already heads the diff with the mutant name and status
            lines += ["```diff", diff, "```", ""]
        if len(shown) > MAX_SHOWN_SURVIVORS:
            lines.append(f"{len(shown) - MAX_SHOWN_SURVIVORS} more not shown.")
        lines.append("</details>")
    lines += [f"\n{section}" for section in checks.notes + checks.sections]
    lines += ["", "FAIL: " + "; ".join(verdict.failures), "", DOC_LINE] if verdict.failures else ["", "PASS"]
    return "\n".join(lines) + "\n"


def report_error(message: str) -> None:
    """Put an error that stops the check where the PR author sees it: an annotation on the check and the job summary."""
    if os.environ.get("GITHUB_ACTIONS"):
        print(f"::error title=Mutation ratchet::{message.splitlines()[0]}")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(f"## Mutation ratchet: error\n\n```\n{message}\n```\n\n{DOC_LINE}\n")


def load_config(merge_base: str) -> dict[str, Any]:
    """[tool.mutmut] as the base branch has it, so a change cannot loosen its own check.

    A base cut before the table landed, like an older feature branch, gets main's instead.
    """
    for ref in (merge_base, DEFAULT_BRANCH):
        try:
            config: dict[str, Any] = tomllib.loads(git("show", f"{ref}:pyproject.toml"))["tool"]["mutmut"]
            return config
        except (KeyError, subprocess.CalledProcessError):
            continue
    # reachable only until [tool.mutmut] first lands on main
    print(f"Neither the base branch nor {DEFAULT_BRANCH} has [tool.mutmut]. Using the working tree's.")
    fallback: dict[str, Any] = tomllib.loads(Path("pyproject.toml").read_text())["tool"]["mutmut"]
    return fallback


def surviving_count(results: dict[str, str]) -> int:
    """Survivors in a results map: the statuses the per-module table counts as surviving."""
    return sum(1 for status in results.values() if status in SURVIVED)


def read_results(path: str) -> dict[str, str] | None:
    """The results map in a run's `--output` file, or None when the file does not hold one."""
    try:
        loaded = json.loads(Path(path).read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(loaded, dict) or not all(isinstance(status, str) for status in loaded.values()):
        return None
    return loaded


def previous_surviving(path: str | None) -> int | None:
    """Survivor count in a previous run's `--output` file, or None with nothing to compare against.

    The file is missing on the first night, after artifact expiry and when the fetch failed, and a
    night must not fail over a bad artifact, so a file that does not hold a non-empty results map
    counts the same.
    """
    if path is None:
        return None
    loaded = read_results(path)
    return surviving_count(loaded) if loaded else None


def whole_package_report(results: dict[str, str], budget_note: str, previous: int | None, shard: str = "") -> str:
    """The per-module survivor table with the totals and the delta against the previous run's results.

    `budget_note` marks a run the budget stopped: its counts are a floor, mutants the run never
    reached stay `not checked`, and comparing a floor against a full night would read as a drop,
    so the partial report carries the note instead of a delta. `shard` names the part of the
    package a `--shard` run mutated, whose counts are compared only once `--merge` adds them up.
    """
    totals: dict[str, Counter[str]] = {}
    for mutant, status in results.items():
        module = mutant.partition("__mutmut_")[0].rpartition(".")[0]
        totals.setdefault(module, Counter())["survived" if status in SURVIVED else "other"] += 1
    lines = [budget_note, ""] if budget_note else []
    lines += ["| Module | Mutants | Surviving |", "|---|---|---|"]
    for module, counts in sorted(totals.items(), key=lambda kv: -kv[1]["survived"]):
        lines.append(f"| `{module}` | {sum(counts.values())} | {counts['survived']} |")
    surviving = surviving_count(results)
    if budget_note:
        not_reached = sum(1 for status in results.values() if status == "not checked")
        floor = "The counts are a floor, so there is no delta against the previous run."
        lines += ["", f"{len(results)} mutants, {surviving} surviving, {not_reached} not reached. {floor}"]
    elif shard:
        lines += ["", f"{len(results)} mutants, {surviving} surviving in {shard}. The merge job compares the whole night."]
    elif previous is None:
        lines += ["", f"{len(results)} mutants, {surviving} surviving. No previous run to compare against."]
    else:
        delta = f"(previous run: {previous}, delta {surviving - previous:+d})"
        lines += ["", f"{len(results)} mutants, {surviving} surviving {delta}."]
    return "\n".join(lines) + "\n"


def parse_shard(value: str) -> tuple[int, int]:
    """`--shard N/M`: the 1-based shard N of M. argparse reports the ArgumentTypeError as a usage error."""
    index, sep, count = value.partition("/")
    if not (sep and index.isdigit() and count.isdigit() and 1 <= int(index) <= int(count)):
        raise argparse.ArgumentTypeError(f"expected N/M with 1 <= N <= M, got {value!r}")
    return int(index), int(count)


def shard_files(sizes: dict[str, int], index: int, count: int) -> list[str]:
    """The files shard `index` of `count` mutates, from each file's size in bytes.

    Every file lands in exactly one shard: largest first, each to the shard with the fewest bytes so
    far. Size stands in for the mutant count, which is unknown until mutmut runs. Ties break on the
    path and the shard number, so every shard of one commit computes the same split.
    """
    loads = [0] * count
    groups: list[list[str]] = [[] for _ in range(count)]
    for path in sorted(sizes, key=lambda f: (-sizes[f], f)):
        lightest = min(range(count), key=lambda i: (loads[i], i))
        groups[lightest].append(path)
        loads[lightest] += sizes[path]
    return sorted(groups[index - 1])


def shard_functions(weights: dict[str, float], index: int, count: int) -> list[str]:
    """The functions shard `index` of `count` mutates, balanced by estimated runtime weight.

    Largest-weight-first greedy bin packing: ties break on the mangled function name and the shard
    number, so every shard of the same stats bundle computes the exact same partition.
    """
    loads = [0.0] * count
    groups: list[list[str]] = [[] for _ in range(count)]
    for fn in sorted(weights, key=lambda name: (-weights[name], name)):
        lightest = min(range(count), key=lambda i: (loads[i], i))
        groups[lightest].append(fn)
        loads[lightest] += weights[fn]
    return sorted(groups[index - 1])


def run_prepare_stats(side: Side, max_children: int, pytest_args: list[str]) -> dict[str, float]:
    """Generate mutants and collect whole-package mutmut stats once, retrying one flaky setup failure."""
    output = ""
    run: subprocess.CompletedProcess[str] | None = None
    for attempt in range(2):
        run = mutmut_python(side.tree, "-c", PREPARE_STATS_SOURCE, str(max_children))
        output = (run.stdout + run.stderr).replace("\r", "\n")
        if run.returncode == 0:
            for line in reversed(output.splitlines()):
                if line.startswith(PREPARE_TIMINGS_PREFIX):
                    raw = json.loads(line.removeprefix(PREPARE_TIMINGS_PREFIX))
                    if isinstance(raw, dict):
                        return {str(k): float(v) for k, v in raw.items()}
            return {"mutant_generation_seconds": 0.0, "stats_collection_seconds": 0.0}
        if NO_COVERING_TESTS in output:
            return {"mutant_generation_seconds": 0.0, "stats_collection_seconds": 0.0}
        if not any(marker in output for marker in SETUP_FAILURES):
            break
        if attempt == 1:
            raise diagnose_setup_failure(side, pytest_args)
        side.note = "mutmut's setup test run failed once and passed on retry"
    detail = "\n".join(line for line in output.splitlines() if line.strip() and not SPINNER.match(line))
    code = run.returncode if run is not None else -1
    raise MutationRunError(f"Preparing mutation stats failed in {side.tree} (exit {code}):\n{detail[-3000:]}")


def mutmut_python(tree: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**harness_env(tree), "MUTATION_MEMORY_HEADROOM": str(MUTANT_MEMORY_HEADROOM)}
    return run_bounded([sys.executable, *args], tree, env)


def load_prepared_stats(path: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Load and validate a `--prepare-stats` JSON bundle."""
    try:
        loaded = json.loads(Path(path).read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise MutationRunError(f"Invalid mutation stats file {path!r}: {e}") from e
    if not isinstance(loaded, dict):
        raise MutationRunError(f"Invalid mutation stats file {path!r}: expected JSON object")
    mutmut_stats = loaded.get("mutmut_stats")
    functions_meta = loaded.get("functions")
    if not isinstance(mutmut_stats, dict) or not isinstance(functions_meta, dict):
        raise MutationRunError(f"Invalid mutation stats file {path!r}: missing mutmut_stats or functions")
    return mutmut_stats, functions_meta


def prepare_stats_report(bundle: dict[str, Any]) -> str:
    """Format phase timings and top weighted modules for a `--prepare-stats` run."""
    phase = bundle.get("phase_seconds", {})
    functions_meta = bundle.get("functions", {})
    by_module: dict[str, list[float | int]] = {}
    total_mutants = 0
    total_weight_s = 0.0
    for fn, info in functions_meta.items():
        mod = fn.rpartition(".")[0]
        mutants = len(info.get("mutants", []))
        weight_s = float(info.get("weight_seconds", 0.0))
        total_mutants += mutants
        total_weight_s += weight_s
        entry = by_module.setdefault(mod, [0, 0, 0.0])
        entry[0] += 1
        entry[1] += mutants
        entry[2] += weight_s
    lines = [
        "### Prepared whole-package mutation stats",
        "",
        (
            f"Functions: {len(functions_meta)}, mutants: {total_mutants}, "
            f"estimated serial weight: {total_weight_s / 3600:.2f}h "
            f"(gen {phase.get('mutant_generation_seconds', 0.0):.1f}s, "
            f"stats {phase.get('stats_collection_seconds', 0.0):.1f}s, "
            f"total {phase.get('total', 0.0):.1f}s)."
        ),
        "",
        "| Module | Functions | Mutants | Est. weight (min) |",
        "|---|---|---|---|",
    ]
    for mod, (fn_count, mut_count, weight_s) in sorted(by_module.items(), key=lambda kv: (-float(kv[1][2]), kv[0]))[:15]:
        lines.append(f"| `{mod}` | {int(fn_count)} | {int(mut_count)} | {float(weight_s) / 60:.1f} |")
    return "\n".join(lines) + "\n"


def prepare_stats(args: argparse.Namespace) -> None:
    """Collect whole-package mutmut stats and per-function runtime weights once for `--shard --stats`."""
    started = time.monotonic()
    config: dict[str, Any] = tomllib.loads(Path("pyproject.toml").read_text())["tool"]["mutmut"]
    workdir = Path(tempfile.mkdtemp(prefix="mutation-prepare-"))
    global HARNESS_DIR
    HARNESS_DIR = workdir.parent / (workdir.name + "-harness")
    bundle: dict[str, Any] = {}
    try:
        export_working_tree(workdir)
        side = Side(tree=workdir, tests=unit_suite(workdir), pragmas_stripped=strip_no_mutate_pragmas(workdir))
        files = sorted(str(p.relative_to(workdir)) for p in (workdir / SOURCE_PREFIX).rglob("*.py"))
        files = [f for f in files if mutable(f, config.get("do_not_mutate", []))]
        pytest_args = [str(a) for a in config.get("pytest_add_cli_args", [])]
        write_config(workdir, config, files, side.tests)
        PROGRESS.stage = "collecting whole-package mutation stats"
        phase = run_prepare_stats(side, args.max_children, pytest_args)
        stats_path = workdir / "mutants" / "mutmut-stats.json"
        if stats_path.is_file():
            mutmut_stats: dict[str, Any] = json.loads(stats_path.read_text())
        else:
            mutmut_stats = {
                "tests_by_mangled_function_name": {},
                "duration_by_test": {},
                "stats_time": 0.0,
                "function_hashes": {},
                "function_dependencies": {},
                "config_fingerprint": {},
                "watched_file_hashes": {},
                "git_commit": None,
            }
        tests_by_fn: dict[str, list[str]] = mutmut_stats.get("tests_by_mangled_function_name", {})
        durations: dict[str, float] = mutmut_stats.get("duration_by_test", {})
        functions_meta: dict[str, dict[str, Any]] = {}
        for rel in files:
            meta_path = workdir / "mutants" / (rel + ".meta")
            if not meta_path.is_file():
                continue
            exit_codes: dict[str, int | None] = json.loads(meta_path.read_text()).get("exit_code_by_key", {})
            by_fn: dict[str, list[str]] = {}
            for mutant_name in exit_codes:
                fn = mutant_name.partition("__mutmut_")[0]
                by_fn.setdefault(fn, []).append(mutant_name)
            for fn, fn_mutants in sorted(by_fn.items()):
                covering = tests_by_fn.get(fn, [])
                est_test_s = sum(float(durations.get(t, 0.0)) for t in covering)
                sorted_mutants = sorted(fn_mutants, key=mutant_order)
                weight_s = len(sorted_mutants) * (MUTANT_OVERHEAD_S + est_test_s)
                functions_meta[fn] = {
                    "path": rel,
                    "mutants": sorted_mutants,
                    "covering_tests": len(covering),
                    "estimated_test_seconds": round(est_test_s, 6),
                    "weight_seconds": round(weight_s, 6),
                }
        phase["total"] = round(time.monotonic() - started, 3)
        bundle = {
            "version": 1,
            "phase_seconds": phase,
            "mutmut_stats": mutmut_stats,
            "functions": functions_meta,
        }
    except BudgetExhausted:
        message = f"Ran out of the {args.budget_minutes:g} minute budget while {PROGRESS.stage}."
        print(f"ERROR: {message}")
        report_error(message)
        sys.exit(1)
    except MutationRunError as e:
        print(f"ERROR: {e}")
        report_error(str(e))
        sys.exit(1)
    finally:
        if args.keep:
            print(f"Mutation tree kept in {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)
            shutil.rmtree(harness_dir(), ignore_errors=True)

    out_path = Path(args.prepare_stats)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, indent=2) + "\n")
    summary = prepare_stats_report(bundle)
    print(summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(summary)


def format_shard_timings(paths: list[str]) -> str:
    """Format a Markdown per-shard timing table from `--timings-output` files."""
    rows: list[tuple[int, str, dict[str, Any]]] = []
    for path in paths:
        try:
            loaded = json.loads(Path(path).read_text())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(loaded, dict):
            continue
        idx = loaded.get("shard_index")
        rows.append((int(idx) if isinstance(idx, int) else 0, path, loaded))
    if not rows:
        return ""
    rows.sort(key=lambda r: (r[0], r[1]))
    lines = [
        "| Shard | Functions | Mutants | Est. weight (min) | Wall time (min) | Not reached |",
        "|---|---|---|---|---|---|",
    ]
    for _, path, d in rows:
        idx, cnt = d.get("shard_index"), d.get("shard_count")
        label = f"{idx}/{cnt}" if isinstance(idx, int) and isinstance(cnt, int) else path
        est = d.get("estimated_weight_seconds")
        est_min = f"{float(est) / 60:.1f}" if isinstance(est, (int, float)) else "-"
        wall_min = f"{float(d.get('total_seconds', 0.0)) / 60:.1f}"
        lines.append(
            f"| {label} | {d.get('functions', 0)} | {d.get('mutants', 0)} | {est_min} | {wall_min} | {d.get('not_checked', 0)} |"
        )
    return "\n".join(lines) + "\n"


def _module_breakdown(results: dict[str, str]) -> dict[str, dict[str, int]]:
    totals: dict[str, dict[str, int]] = {}
    for mutant, status in results.items():
        mod = mutant.partition("__mutmut_")[0].rpartition(".")[0]
        entry = totals.setdefault(mod, {"mutants": 0, "surviving": 0, "not_checked": 0})
        entry["mutants"] += 1
        if status in SURVIVED:
            entry["surviving"] += 1
        if status == "not checked":
            entry["not_checked"] += 1
    return totals


def merge_shards(args: argparse.Namespace) -> None:
    """Combine the `--shard` runs' `--output` files into one whole-package report and `--output`.

    The merged map is what one unsharded night would have written, so the delta against the previous
    night and the next night's baseline work as before. A night with a shard missing, unreadable or
    stopped by its budget (mutants left `not checked`) is partial: the report says which, carries no
    delta, and the merge exits 1 so the run is not taken as the next baseline.
    """
    results: dict[str, str] = {}
    problems: list[str] = []
    for path in args.merge:
        shard = read_results(path)
        # a shard that ran writes at least one mutant (an empty shard refuses to run), so `{}` is a
        # shard that never got as far as its results
        if not shard:
            problems.append(f"`{path}` holds no shard results")
            continue
        if any(status == "not checked" for status in shard.values()):
            problems.append(f"`{path}` stopped before checking every mutant")
        results.update(shard)
    if len(args.merge) < args.expect_shards:
        problems.append(f"{args.expect_shards - len(args.merge)} of {args.expect_shards} shards wrote no results")
    budget_note = f"Partial night: {'; '.join(problems)}." if problems else ""
    summary = whole_package_report(results, budget_note, previous_surviving(args.previous_results))
    timing_table = format_shard_timings(args.shard_timings) if args.shard_timings else ""
    if timing_table:
        if budget_note:
            summary = summary.replace(f"{budget_note}\n\n", f"{budget_note}\n\n{timing_table}\n", 1)
        else:
            summary = f"{timing_table}\n{summary}"
    print(summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(summary)
    Path(args.output).write_text(json.dumps(results, indent=2) + "\n")
    if budget_note:
        if os.environ.get("GITHUB_ACTIONS"):
            print(f"::error title=Nightly mutation::{budget_note}")
        sys.exit(1)


def whole_package(args: argparse.Namespace) -> None:
    """Mutate every source file against the full unit suite and report survivors per module. Takes hours.

    A run the budget stops still reads what settled, reports it as a partial table, writes `--output`
    and exits 1, so the workflow's step summary and artifact carry what the night reached. A `--shard`
    run whose partial read failed leaves `--output` unwritten, so `--merge` reports the shard missing.
    """
    started = time.monotonic()
    config: dict[str, Any] = tomllib.loads(Path("pyproject.toml").read_text())["tool"]["mutmut"]
    workdir = Path(tempfile.mkdtemp(prefix="mutation-all-"))
    global HARNESS_DIR, BUDGET
    HARNESS_DIR = workdir.parent / (workdir.name + "-harness")
    budget_note = ""
    shard = ""
    results: dict[str, str] = {}
    unreadable = False
    wanted_fns: set[str] = set()
    estimated_weight_s: float | None = None
    selected_files_count = 0
    selected_tests_count = 0
    mutmut_seconds = 0.0
    read_seconds = 0.0
    try:
        export_working_tree(workdir)
        side = Side(tree=workdir, tests=unit_suite(workdir), pragmas_stripped=strip_no_mutate_pragmas(workdir))
        files = sorted(str(p.relative_to(workdir)) for p in (workdir / SOURCE_PREFIX).rglob("*.py"))
        files = [f for f in files if mutable(f, config.get("do_not_mutate", []))]
        globs: list[str] = []
        skip_mutmut = False
        if args.stats:
            mutmut_stats, functions_meta = load_prepared_stats(args.stats)
            weights = {fn: float(info.get("weight_seconds", 0.0)) for fn, info in functions_meta.items()}
            if args.shard:
                index, count = args.shard
                mine_fns = shard_functions(weights, index, count)
                mine_files = sorted({str(functions_meta[fn]["path"]) for fn in mine_fns})
                shard = f"shard {index} of {count} ({len(mine_fns)} of {len(functions_meta)} functions across {len(mine_files)} source files)"
                if not mine_fns:
                    # mutmut reads an empty glob/only_mutate as every file, so an empty shard would redo the whole package
                    raise MutationRunError(f"{shard.capitalize()} has nothing to mutate. Use fewer shards.")
                print(f"Mutating {shard}.")
            else:
                mine_fns = sorted(functions_meta)
                mine_files = sorted({str(functions_meta[fn]["path"]) for fn in mine_fns})
            wanted_fns = set(mine_fns)
            estimated_weight_s = sum(weights[fn] for fn in mine_fns)
            tests_by_fn = mutmut_stats.get("tests_by_mangled_function_name", {})
            covering_nodes = {t for fn in mine_fns for t in tests_by_fn.get(fn, [])}
            mine_tests = sorted({t.split("::")[0] for t in covering_nodes} & set(side.tests))
            selected_files_count, selected_tests_count = len(mine_files), len(mine_tests)
            if not mine_tests:
                # No covering tests for any function in this shard: mutmut's forced-fail check would fail with no tests.
                skip_mutmut = True
                results = {str(m): "no tests" for fn in mine_fns for m in functions_meta[fn].get("mutants", [])}
            else:
                files = mine_files
                globs = [f"{fn}__mutmut_*" for fn in mine_fns]
                write_config(workdir, config, files, mine_tests)
                (workdir / "mutants").mkdir(parents=True, exist_ok=True)
                # Empty config_fingerprint skips mutmut's test_selection invalidation so pre-collected stats are reused.
                preloaded = {**mutmut_stats, "config_fingerprint": {}}
                (workdir / "mutants" / "mutmut-stats.json").write_text(json.dumps(preloaded))
        else:
            if args.shard:
                index, count = args.shard
                sizes = {f: (workdir / f).stat().st_size for f in files}
                mine = shard_files(sizes, index, count)
                shard = f"shard {index} of {count} ({len(mine)} of {len(files)} source files)"
                if not mine:
                    # mutmut reads an empty only_mutate as every file, so an empty shard would redo the whole package
                    raise MutationRunError(f"{shard.capitalize()} has nothing to mutate. Use fewer shards.")
                print(f"Mutating {shard}.")
                files = mine
            selected_files_count, selected_tests_count = len(files), len(side.tests)
            write_config(workdir, config, files, side.tests)

        if not skip_mutmut:
            PROGRESS.stage = "mutating the whole package"
            t_run = time.monotonic()
            try:
                run_mutmut(side, globs, args.max_children, [str(a) for a in config.get("pytest_add_cli_args", [])])
                mutmut_seconds = time.monotonic() - t_run
                PROGRESS.stage = "reading the results"
                t_read = time.monotonic()
                read = mutmut(workdir, "results", "--all", "true")
                read_seconds = time.monotonic() - t_read
                if read.returncode != 0:
                    raise MutationRunError(
                        f"mutmut results failed in {workdir} (exit {read.returncode}):\n{read.stderr[-3000:]}"
                    )
            except BudgetExhausted:
                mutmut_seconds = time.monotonic() - t_run
                # the budget is spent, so reading what the run settled must not go back through it
                BUDGET = Budget(None)
                budget_note = f"Ran out of the {args.budget_minutes:g} minute budget while {PROGRESS.stage}."
                t_read = time.monotonic()
                read = mutmut(workdir, "results", "--all", "true")
                read_seconds = time.monotonic() - t_read
                if read.returncode != 0:
                    # the kill can land mid-write and leave mutant state `mutmut results` refuses, so say
                    # what broke instead of passing a short table off as everything the night settled
                    print(f"mutmut results failed after the budget stop (exit {read.returncode}):\n{read.stderr[-3000:]}")
                    budget_note += " Reading the partial results failed, so the table may be missing mutants."
                    unreadable = True
            for line in read.stdout.splitlines():
                mutant, sep, status = line.strip().rpartition(": ")
                if sep and "__mutmut_" in mutant:
                    if not wanted_fns or mutant.partition("__mutmut_")[0] in wanted_fns:
                        results[mutant] = status
        if args.stats and not budget_note and not unreadable:
            expected = {str(m) for fn in wanted_fns for m in functions_meta[fn].get("mutants", [])}
            missing = expected - results.keys()
            if missing:
                raise MutationRunError(
                    f"Prepared stats list {len(missing)} mutants absent from this run; "
                    f"the stats bundle may be from another tree: {', '.join(sorted(missing)[:3])}"
                )
    except MutationRunError as e:
        print(f"ERROR: {e}")
        report_error(str(e))
        sys.exit(1)
    finally:
        if args.keep:
            print(f"Mutation tree kept in {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)
            shutil.rmtree(harness_dir(), ignore_errors=True)
    # a shard's counts cover part of the package, so only the merge compares them with a whole night
    previous = None if shard else previous_surviving(args.previous_results)
    summary = whole_package_report(results, budget_note, previous, shard)
    print(summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(summary)
    if shard and unreadable:
        # a truncated table can hold no `not checked` entry, so the merge would take it as a complete
        # shard; leaving --output unwritten makes the merge count this shard as missing instead
        print(f"Not writing {args.output}: the shard's partial results could not be read in full.")
    else:
        Path(args.output).write_text(json.dumps(results, indent=2) + "\n")
        if args.timings_output:
            distinct_fns = len(wanted_fns) if wanted_fns else len({m.partition("__mutmut_")[0] for m in results})
            timings_record: dict[str, Any] = {
                "shard_index": args.shard[0] if args.shard else None,
                "shard_count": args.shard[1] if args.shard else None,
                "functions": distinct_fns,
                "files": selected_files_count,
                "test_files": selected_tests_count,
                "mutants": len(results),
                "surviving": surviving_count(results),
                "not_checked": sum(1 for s in results.values() if s == "not checked"),
                "estimated_weight_seconds": round(estimated_weight_s, 3) if estimated_weight_s is not None else None,
                "mutmut_run_seconds": round(mutmut_seconds, 3),
                "results_read_seconds": round(read_seconds, 3),
                "total_seconds": round(time.monotonic() - started, 3),
                "budget_exhausted": bool(budget_note),
                "modules": _module_breakdown(results),
            }
            Path(args.timings_output).write_text(json.dumps(timings_record, indent=2) + "\n")
    if budget_note:
        if os.environ.get("GITHUB_ACTIONS"):
            print(f"::error title=Nightly mutation::{budget_note}")
        sys.exit(1)


def red_base(base_ref: str, merge_base: str, failure: SetupFailure) -> MutationRunError:
    return MutationRunError(
        f"The base branch {base_ref} at {merge_base[:8]} fails its own unit tests in the mutation tree, "
        f"so there is nothing to compare this change against. Fix {base_ref} first. "
        f"Every PR fails this check until then.\n{failure.details()}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Mutation ratchet over the functions changed since the base branch.")
    parser.add_argument("--base", default="origin/main", help="Branch the change merges into (default: origin/main)")
    parser.add_argument("--all", action="store_true", help="Mutate the whole package and report survivors per module")
    parser.add_argument("--max-children", type=int, default=os.cpu_count() or 4, help="Parallel mutmut workers")
    parser.add_argument("--keep", action="store_true", help="Keep the mutation trees for debugging")
    parser.add_argument("--output", default="mutation.json", help="Where to write the full results")
    parser.add_argument(
        "--previous-results",
        help="With --all: a previous run's --output file, for the night over night delta in the report",
    )
    parser.add_argument(
        "--budget-minutes",
        type=float,
        help="Stop and fail with a partial report after this long, inside the CI job's own timeout",
    )
    parser.add_argument(
        "--shard",
        type=parse_shard,
        metavar="N/M",
        help="With --all: mutate only shard N of M balanced groups (by file size, or function weight with --stats)",
    )
    parser.add_argument(
        "--prepare-stats",
        metavar="STATS",
        help="With --all: pre-collect mutmut stats and per-function runtime weights into STATS",
    )
    parser.add_argument(
        "--stats",
        metavar="STATS",
        help="With --all: reuse a --prepare-stats bundle to skip stats collection and balance shards by weight",
    )
    parser.add_argument(
        "--timings-output",
        metavar="TIMINGS",
        help="With --all: write phase and module timing diagnostics to TIMINGS",
    )
    parser.add_argument(
        "--merge",
        nargs="*",
        metavar="RESULTS",
        help="With --all: combine the --output files of the --shard runs instead of mutating (none found is a partial night)",
    )
    parser.add_argument(
        "--expect-shards",
        type=int,
        metavar="M",
        help="With --merge (required): the number of shards, so a shard that wrote no file makes the night partial",
    )
    parser.add_argument(
        "--shard-timings",
        nargs="*",
        metavar="TIMINGS",
        help="With --merge: include a per-shard timing table from --timings-output files",
    )
    args = parser.parse_args()
    merging = args.merge is not None
    if (args.shard or merging or args.prepare_stats or args.stats or args.timings_output) and not args.all:
        if args.prepare_stats or args.stats or args.timings_output:
            parser.error("--prepare-stats, --stats and --timings-output need --all")
        parser.error("--shard and --merge need --all")
    if args.prepare_stats and (args.shard or merging or args.stats or args.timings_output):
        parser.error("--prepare-stats runs alone with --all")
    if args.shard and merging:
        parser.error("--shard and --merge are separate runs")
    if args.stats and merging:
        parser.error("--stats and --merge are separate runs")
    if args.timings_output and merging:
        parser.error("--timings-output and --merge are separate runs")
    if args.shard_timings is not None and not merging:
        parser.error("--shard-timings needs --merge")
    if args.expect_shards is not None and not merging:
        parser.error("--expect-shards needs --merge")
    if merging and (args.expect_shards is None or args.expect_shards < 1):
        parser.error("--merge needs --expect-shards M with M of at least 1")
    global BUDGET
    BUDGET = Budget(args.budget_minutes)
    if args.all:
        if args.prepare_stats:
            prepare_stats(args)
        elif merging:
            merge_shards(args)
        else:
            whole_package(args)
        return

    merge_base = git("merge-base", args.base, "HEAD").strip()
    config = load_config(merge_base)
    do_not_mutate = [str(p) for p in config.get("do_not_mutate", [])]
    checks = static_checks(merge_base, config)
    try:
        touched = touched_functions(merge_base, do_not_mutate)
    except SyntaxError as e:
        # check_unchecked already failed on it. The tests could not import it either
        nothing_to_mutate(f"{e.filename} does not parse, so nothing can run.", args, merge_base, checks)
        return
    changed_tests = changed_test_files(merge_base) + changed_test_support(merge_base)
    if not (touched.existing or touched.new or touched.deleted or changed_tests):
        message = f"No functions under {SOURCE_PREFIX} and no tests changed since {args.base}. Nothing to mutate."
        nothing_to_mutate(message, args, merge_base, checks)
        return

    pytest_args = [str(a) for a in config.get("pytest_add_cli_args", [])]
    workdir = Path(tempfile.mkdtemp(prefix="mutation-"))
    global HARNESS_DIR
    HARNESS_DIR = workdir / "harness"
    base: Side | None = None
    head: Side | None = None
    shortcut = Shortcut()
    try:
        export_base(merge_base, workdir / "base")
        (workdir / "head").mkdir()
        export_working_tree(workdir / "head")
        stripped = {side: strip_no_mutate_pragmas(workdir / side) for side in ("base", "head")}
        PROGRESS.stage = "finding the functions the changed tests run"
        base_tests, head_tests = tests_in_scope(merge_base, workdir / "base", workdir / "head")
        if base_tests or head_tests:
            add_functions_run_by_changed_tests(touched, workdir / "base", workdir / "head", base_tests, head_tests)
        # the changed-tests-first pass runs whole files: a test the change adds settles nothing on the base
        tests = test_files_of(base_tests + head_tests)
        if not (touched.base_names or touched.head_names):
            nothing_to_mutate(f"No function in scope since {args.base}. Nothing to mutate.", args, merge_base, checks)
            return
        print(
            f"Mutating {len(touched.existing)} existing ({len(touched.via_tests)} via changed tests), "
            f"{len(touched.new)} new and {len(touched.deleted)} deleted functions against {args.base} ({merge_base[:8]})."
        )
        everything = sorted(set(touched.base_names) | set(touched.head_names))
        via = sorted(touched.via_tests)
        if via:
            PROGRESS.stage, PROGRESS.pending = "running the changed tests against the base", everything
            try:
                base_changed = run_changed_tests(
                    workdir / "base", via, tests, config, args.max_children, stripped["base"], False
                )
            except SetupFailure as e:
                raise red_base(args.base, merge_base, e) from e
            PROGRESS.stage = "running the changed tests against the head"
            head_changed = run_changed_tests(workdir / "head", via, tests, config, args.max_children, stripped["head"], True)
            shortcut = split_by_changed_tests(via, base_changed, head_changed)
            print(
                f"The changed tests settled {shortcut.settled} mutants the same way on both sides. "
                f"{len(shortcut.undecided)} need the rest of the suite, {len(shortcut.in_full)} functions run in full."
            )
        else:
            head_changed, shortcut = None, Shortcut()
        changed = [(b, h) for b, h in touched.existing if h not in touched.via_tests]
        base_names = [b for b, _ in changed] + touched.deleted + shortcut.in_full
        head_names = [h for _, h in changed] + touched.new + shortcut.in_full
        if touched.base_names:
            PROGRESS.stage, PROGRESS.pending = "mutating the base", everything
            try:
                base = run_side(
                    workdir / "base", base_names, config, args.max_children, stripped["base"], mutants=shortcut.on("base")
                )
            except SetupFailure as e:
                raise red_base(args.base, merge_base, e) from e
        head = Side(tree=workdir / "head", pragmas_stripped=stripped["head"])
        if touched.head_names:
            PROGRESS.stage, PROGRESS.pending = "mutating the head", sorted(touched.head_names)
            head = run_side(
                workdir / "head", head_names, config, args.max_children, stripped["head"], True, mutants=shortcut.on("head")
            )
        head.canary_failed = head.canary_failed or bool(head_changed and head_changed.canary_failed)
        if base is not None:
            settle_undecided(shortcut, base, head)
        verdict = judge(touched, base, head, pytest_args)
        verdict.failures += checks.failures
        PROGRESS.stage, PROGRESS.pending = "writing the report", []
        summary = report(args.base, touched, base, head, verdict, checks, shortcut.settled)
        annotated = annotations(head, verdict, checks)
    except BudgetExhausted:
        out_of_budget(args, merge_base, touched, base, head, checks)
    except MutationRunError as e:
        print(f"ERROR: {e}\n{DOC_LINE}")
        report_error(str(e))
        sys.exit(1)
    finally:
        if args.keep:
            print(f"Mutation trees kept in {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)

    # every path that leaves head unset has already exited
    assert head is not None
    record: dict[str, Any] = {
        "base": args.base,
        "merge_base": merge_base,
        "existing": touched.existing,
        "new": touched.new,
        "deleted": touched.deleted,
        "via_tests": sorted(touched.via_tests),
        "settled_by_changed_tests": shortcut.settled,
        "undecided_by_changed_tests": shortcut.undecided,
        "run_in_full": shortcut.in_full,
        "base_results": base.results if base else {},
        "head_results": head.results,
        "flaky": verdict.flaky,
        "flukes": verdict.flukes,
        "carried": verdict.carried,
        "unchecked": checks.unchecked,
        "pragmas_stripped": head.pragmas_stripped,
        "canary_failed": head.canary_failed,
        "failures": verdict.failures,
    }
    publish(summary, record, args.output, annotated)


if __name__ == "__main__":
    main()
