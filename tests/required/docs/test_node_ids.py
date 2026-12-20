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
"""Node IDs collected under tests/required/docs must select their tests again in the same interpreter.

The mutation run records the node IDs that cover each function, then forks its workers from a process that has
already run a warm-up --collect-only, so each worker's run of those IDs is a second collection in that interpreter.
pytest keeps the ids it generated on the parametrize mark and escapes them again on a second collection, so an id
with a newline or a backslash no longer matches: exit code 4, which the run records as a timeout without running a
test (#1222).
"""

import json
import subprocess
import sys
from pathlib import Path

# Run in a fresh interpreter from the repo root: collect tests/required/docs, pass every collected node ID back to
# pytest.main in the same process, and write both runs' IDs and exit codes to the JSON file in argv[1].
_RECOLLECT = """
import json
import sys

import pytest


class Ids:
    def __init__(self):
        self.ids = []

    def pytest_collection_modifyitems(self, items):
        self.ids = [item.nodeid for item in items]


args = ["--collect-only", "-q", "-p", "no:cacheprovider"]
first, second = Ids(), Ids()
first_code = pytest.main([*args, "tests/required/docs"], plugins=[first])
code = pytest.main([*args, *first.ids], plugins=[second])
with open(sys.argv[1], "w") as out:
    json.dump({"first_code": int(first_code), "code": int(code), "first": first.ids, "second": second.ids}, out)
"""


# Every node ID collected from tests/required/docs, passed back to pytest.main in the same interpreter, collects with
# exit code 0 and selects the same IDs. An id with a newline, like the old 'config.md-data:\n  type: synthetic', exits 4.
def test_collected_node_ids_collect_again_in_process(tmp_path: Path) -> None:
    out = tmp_path / "ids.json"
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, "-c", _RECOLLECT, str(out)], cwd=root, capture_output=True, text=True, timeout=300
    )
    assert out.exists(), result.stdout[-2000:] + result.stderr[-2000:]
    runs = json.loads(out.read_text())
    not_found = [line for line in (result.stdout + result.stderr).splitlines() if "not found" in line]
    # tests/required/docs holds this file too, so a collection error elsewhere still leaves IDs to pass back.
    assert runs["first_code"] == 0, f"exit code {runs['first_code']} collecting tests/required/docs"
    assert runs["first"], "nothing collected under tests/required/docs"
    assert runs["code"] == 0, f"exit code {runs['code']} on the collected IDs: {not_found[:3]}"
    assert runs["second"] == runs["first"]
